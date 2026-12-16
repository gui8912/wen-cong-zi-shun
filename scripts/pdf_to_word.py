# -*- coding: utf-8 -*-
"""
PDF -> Word end-to-end, fully local (no cloud OCR / no multimodal upload).

Pipeline
--------
  1. Every page is rendered at 300DPI and OCR'd. The embedded text layer is
     NEVER trusted (user hard rule: downloaded PDFs carry garbage text layers).
  2. Ruled tables   : projected long horizontal/vertical lines -> rapid_table.
  3. Borderless tables: cell-gap geometry -> multi-grid candidates -> 5-signal
     score (see borderless_table.py, ported from marker).
  4. Multi-column pages: near-full-height vertical gutters split the page into
     columns, and blocks are ordered (page, column, y) so columns don't
     interleave.
  5. Header/footer: page numbers and repeated edge lines are dropped, but
     large-type headings are hoisted to the page top instead of being deleted.
  6. Paragraph merge: horizontal-overlap + vertical-gap double indicator, plus
     a first-line indent test -> no broken lines, no run-together paragraphs.
  7. Assemble blocks (paragraphs + tables) -> python-docx.

Usage
-----
  python pdf_to_word.py INPUT.pdf -o OUTPUT.docx [options]
  python pdf_to_word.py INPUT.pdf -o OUTPUT.md --format md
  python pdf_to_word.py INPUT.pdf -o OUTPUT.docx --no-borderless --debug
  python pdf_to_word.py INPUT.pdf -o OUTPUT.docx --table-mode full --debug

Output is Word (.docx) by default; ``--format md`` writes GitHub-flavoured
Markdown with the same block order, heading levels and table schema.

Models run locally; PPOCRV6 medium weights come from --models-dir,
PDF2WORD_MODELS_DIR, models/PP-OCRv6, or RapidOCR's own weights (first run
may fetch them once). No cloud OCR, no uploads.
"""
import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fitz  # PyMuPDF
import numpy as np

# 可选的本机额外模块目录（作者本机的独立 OCR 环境）；不存在的路径不入 sys.path，
# 免得在别人的机器上留下一个无效且可能遮蔽同名模块的搜索项。
ENGINE_DIR = os.environ.get("PDF2WORD_ENGINE_DIR", "")
if ENGINE_DIR and os.path.isdir(ENGINE_DIR) and ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:                                    # borderless-table reconstruction (optional)
    import borderless_table as btable
except Exception:                       # keep the pipeline runnable without it
    btable = None

try:                                    # 装饰层过滤（斜向水印 / 浅灰底纹 / 红章）
    import deco_filter
except Exception:
    deco_filter = None

try:                                    # 有框表：以印刷框线重建行列
    import table_grid
except Exception:
    table_grid = None

import deskew                            # 歪斜纠偏（纯 cv2，随流水线一起装）
import orient                            # 整页方向校正（90/180/270，纯规则 + 调 OCR 试读）
import xlsx_out                          # 表格导出 xlsx（纯标准库 zipfile）

try:                                    # 复杂图形（流程图/示意图）：检测后截图插入
    import figure_detect
except Exception:
    figure_detect = None

# 版式与断行是核心交付口径，不是可选能力：缺模块必须当场报错，绝不静默
# 退回旧样式/旧判据（用户拿到的成稿会不合规且毫无提示）。其余四个是可选增强。
import docx_style
import md_out
import para_rules


# ----------------------------------------------------------------------------- data
@dataclass
class Line:
    page: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    drop: bool = False
    score: float = 0.0
    table_idx: int = -1   # >=0 means this line belongs to a table region
    col: int = 0          # column index after vertical-gutter splitting
    elevate: bool = False # heading hoisted to the top of its page (never dropped)
    retried: bool = False # came from a high-DPI retry pass of a low-confidence page


@dataclass
class Table:
    page: int
    y0: float
    y1: float
    rows: List[List[str]] = field(default_factory=list)
    source: str = ""
    x0: float = 0.0
    x1: float = 0.0


@dataclass
class Block:
    y0: float
    kind: str            # 'para' | 'table'
    text: str = ""
    rows: List[List[str]] = field(default_factory=list)
    page: int = 0
    col: int = 0
    elevated: bool = False
    x0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    h: float = 0.0       # first-line height (canonical px), used for heading grading
    level: int = 0       # 0 = body text, 1..4 = Heading 1..4
    img: str = ""        # kind='figure' 时的截图路径（SVG/PNG）


# ----------------------------------------------------------------------------- html table
class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: List[List[str]] = []
        self._row: Optional[List[str]] = None
        self._cell: Optional[List[str]] = None
        self._span: int = 1

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        a = dict(attrs)
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
            try:
                self._span = max(1, int(a.get("colspan", "1")))
            except (TypeError, ValueError):
                self._span = 1

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None:
            if self._row is None:
                self._row = []
            txt = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append(txt)
            for _ in range(self._span - 1):
                self._row.append("")
            self._cell = None
            self._span = 1
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def html_to_rows(html: str) -> List[List[str]]:
    p = _TableParser()
    try:
        p.feed(html)
    except Exception:
        pass
    rows = [r for r in p.rows if any(c for c in r)]
    return rows


# ----------------------------------------------------------------------------- canonical space
# 所有 Line/Table 坐标都换算到这一套像素空间（300dpi），与渲染分辨率和重试分辨率无关。
# 理由：自适应重试会让不同页用不同 dpi 渲染，若坐标各按自己的 dpi，跨页的页眉判定、
# 行高中位数、表格边界就全错位了。统一到 canonical 后，--dpi / --retry-dpi 只影响采样精度。
CANON_DPI = 300


# ----------------------------------------------------------------------------- OCR engine
# 作者本机的模型目录只是"优先候选"之一，绝不是运行前提。别的机器上由
# RapidOCR 用自己的 PPOCRV6 medium 权重（首次自动准备），或由 --models-dir 指定。
# 本机候选目录由环境变量给出，代码里不留任何一台机器的绝对路径。
PPV6_DIR = os.environ.get("PDF2WORD_MODELS_FALLBACK", "")
_PPV6_FILES = ("PP-OCRv6_det_medium.onnx", "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
               "PP-OCRv6_rec_medium.onnx", "ppocrv6_dict.txt")


def resolve_models_dir(explicit: str = "") -> str:
    """找一套完整的 PP-OCRv6 medium 权重；找不到返回 ""，交给 RapidOCR 自动准备。"""
    cands = (explicit, os.environ.get("PDF2WORD_MODELS_DIR", ""),
             os.path.join(SCRIPT_DIR, "..", "models", "PP-OCRv6"), PPV6_DIR)
    for c in cands:
        if c and all(os.path.isfile(os.path.join(c, f)) for f in _PPV6_FILES):
            return os.path.abspath(c)
    return ""


def build_ocr(medium: bool = True, models_dir: str = ""):
    """Build local rapidocr engine.

    medium=True -> PP-OCRv6 medium (det 59MB + rec 73MB), highest accuracy, 12 threads.
    medium=False -> built-in small models (whl-bundled), faster but less accurate.

    权重来源：--models-dir / PDF2WORD_MODELS_DIR / 项目内 models/PP-OCRv6 /
    作者本机 D:\\OCR\\models\\PP-OCRv6；都没有时不指定 model_path，由 RapidOCR
    用自带的 PPOCRV6 medium 权重（首次自动准备），仍保持 medium 精度。
    """
    from rapidocr import RapidOCR
    if not medium:
        return RapidOCR()
    os.environ.setdefault("OMP_NUM_THREADS", "12")
    from rapidocr import EngineType, ModelType, OCRVersion
    mdir = resolve_models_dir(models_dir)
    params = {
        "Global.log_level": "warning",
        "Global.use_preprocess_img": True,
        "Global.max_side_len": 8192,
        "EngineConfig.onnxruntime.intra_op_num_threads": 12,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.MEDIUM,
        "Det.limit_side_len": 1600,
        "Det.limit_type": "max",
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": ModelType.MEDIUM,
    }
    if mdir:
        params.update({
            "Det.model_path": os.path.join(mdir, "PP-OCRv6_det_medium.onnx"),
            "Cls.model_path": os.path.join(mdir, "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
            "Rec.model_path": os.path.join(mdir, "PP-OCRv6_rec_medium.onnx"),
            "Rec.rec_keys_path": os.path.join(mdir, "ppocrv6_dict.txt"),
        })
    return RapidOCR(params=params)


# ----------------------------------------------------------------------------- helpers
def _as_list(v):
    """Safely turn a possibly-numpy / None result into a python list (no truth test)."""
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v)


def _has_text_layer(page, min_chars: int = 40) -> bool:
    """DEPRECATED -- not called. Kept for reference only.

    The pipeline now always OCRs (user hard rule: downloaded PDFs carry garbage
    text layers). Do not reintroduce a call to this without the user's explicit
    instruction.
    """
    try:
        txt = page.get_text("text")
    except Exception:
        return False
    cn = len(re.findall(r"[\u4e00-\u9fff]", txt))
    return cn >= min_chars or len(txt.strip()) >= min_chars * 2


def _render(page, dpi: int = 300) -> np.ndarray:
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    elif pix.n == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def _crop_figure(doc, page_idx: int, box: Sequence[float], out_png: str,
                 dpi: int = CANON_DPI, pad: float = 8.0) -> bool:
    """按 canonical 300dpi box 从原页裁出图形区，存 PNG。返回是否成功。"""
    try:
        page = doc[page_idx]
        k = 72.0 / float(CANON_DPI)
        r = fitz.Rect((box[0] - pad) * k, (box[1] - pad) * k,
                      (box[2] + pad) * k, (box[3] + pad) * k)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0),
                              clip=r, alpha=False)
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        pix.save(out_png)
        return True
    except Exception:
        return False


def _crop_from_img(img: np.ndarray, box: Sequence[float], out_png: str,
                   pad: float = 8.0) -> bool:
    """按 canonical 300dpi box 从已渲染（可能已纠偏）的整页图里裁图。

    纠偏过的页不能再用 PDF clip 取图：PDF 里是歪的，裁出来和正文斜向对不上。
    """
    try:
        import cv2
        h, w = img.shape[:2]
        x0 = max(0, int(box[0] - pad))
        y0 = max(0, int(box[1] - pad))
        x1 = min(w, int(box[2] + pad))
        y1 = min(h, int(box[3] + pad))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        crop = img[y0:y1, x0:x1]
        cv2.imwrite(out_png, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        return True
    except Exception:
        return False


def _quad_box(quad):
    """OCR 四元组 -> 外接矩形 (x0, y0, x1, y1)。"""
    try:
        xs = [float(p[0]) for p in quad]
        ys = [float(p[1]) for p in quad]
        return (min(xs), min(ys), max(xs), max(ys))
    except (TypeError, IndexError, ValueError):
        return (0.0, 0.0, 0.0, 0.0)


def _runs(arr: np.ndarray, thresh: float) -> List[Tuple[int, int]]:
    """Return contiguous index runs where arr >= thresh."""
    on = arr >= thresh
    out: List[Tuple[int, int]] = []
    s = None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(on) - 1))
    return out


def _detect_table_boxes(img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect ruled tables by projecting long horizontal + vertical lines.

    Robust to thin lines and short rows (works where cross-point dilation fails):
    a table is a band covered by >=3 long horizontal lines and >=2 long vertical lines.
    """
    try:
        import cv2
    except ImportError:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    # horizontal lines: structure element wide, 1px tall
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 12), 1)))
    # vertical lines: short structure element (must be < typical row height)
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, h // 80))))
    hp = (horiz > 0).sum(axis=1)
    vp = (vert > 0).sum(axis=0)
    h_runs = _runs(hp, w * 0.20)
    v_runs = _runs(vp, h * 0.04)
    boxes: List[Tuple[int, int, int, int]] = []
    if len(h_runs) >= 3 and len(v_runs) >= 2:
        y0 = h_runs[0][0]
        y1 = h_runs[-1][1]
        # Horizontal extent comes from the RULES, not from the outermost vertical
        # line: tables with an open right edge (only left border + row rules) are
        # common, and keying off verticals silently amputates the last column.
        band = horiz[y0:y1 + 1, :]
        cols_hit = np.where((band > 0).any(axis=0))[0]
        if len(cols_hit) >= 2:
            x0, x1 = int(cols_hit[0]), int(cols_hit[-1])
            vx0 = v_runs[0][0]
            vx1 = v_runs[-1][1]
            # never narrower than the verticals we did find
            x0, x1 = min(x0, vx0), max(x1, vx1)
        else:
            x0, x1 = v_runs[0][0], v_runs[-1][1]
        if (y1 - y0) > h * 0.03 and (x1 - x0) > w * 0.12:
            pad = 10
            boxes.append((max(0, x0 - pad), max(0, y0 - pad),
                          min(w, x1 + pad), min(h, y1 + pad)))
    return boxes


def _cluster_rows(rows, med_h: float, gap_factor: float = 2.2):
    """Split grouped OCR rows into vertically contiguous clusters.

    A borderless table is a run of rows with no paragraph-sized vertical gap, so
    gaps wider than ``gap_factor`` x median row height start a new cluster.
    """
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: r[1])
    clusters = [[ordered[0]]]
    for r in ordered[1:]:
        prev = clusters[-1][-1]
        if r[1] - prev[2] > gap_factor * med_h:
            clusters.append([r])
        else:
            clusters[-1].append(r)
    return clusters


def _detect_column_splits(img: np.ndarray) -> List[float]:
    """x positions of near-full-height vertical rules (multi-column gutters).

    Simplified take on docling's separator-graph reading order: rather than
    porting the full 1.3k-line implementation, detect only the unambiguous case
    -- a vertical rule spanning >=45% of the page height, away from the margins.
    Newspapers, two-column reports and side-by-side forms all look like this.
    """
    try:
        import cv2
    except ImportError:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(h * 0.30))))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    vp = (vert > 0).sum(axis=0)
    splits: List[float] = []
    for a, b in _runs(vp, h * 0.45):
        cx = (a + b) / 2.0
        if w * 0.15 < cx < w * 0.85:
            splits.append(cx)
    return splits


def _validate_splits(splits: List[float], lines: List[Line],
                     min_each_side: int = 3) -> List[float]:
    """Keep only gutters that actually have text on both sides.

    Guards against decorative rules (borders, table sides, letterheads) being
    mistaken for column separators.
    """
    keep: List[float] = []
    for s in splits:
        left = sum(1 for l in lines if l.x1 < s)
        right = sum(1 for l in lines if l.x0 > s)
        if left >= min_each_side and right >= min_each_side:
            keep.append(s)
    return keep


def _assign_columns(lines: List[Line], splits: List[float]) -> None:
    """Tag each line with its column index (0 = leftmost)."""
    if not splits:
        for ln in lines:
            ln.col = 0
        return
    ordered = sorted(splits)
    for ln in lines:
        cx = (ln.x0 + ln.x1) / 2.0
        ln.col = sum(1 for s in ordered if cx > s)


def _merge_iv(iv, min_gap: float):
    """Merge 1-D intervals and return the whitespace runs between them."""
    iv = sorted((a, b) for a, b in iv if b > a)
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 0.5:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    gaps = []
    for i in range(len(merged) - 1):
        g0, g1 = merged[i][1], merged[i + 1][0]
        if g1 - g0 >= min_gap:
            gaps.append((g0, g1))
    return merged, gaps


def _split_by_gaps(boxes, gaps, axis: str):
    """Bucket boxes into bands cut by the given gaps (axis='y' | 'x')."""
    bands = []
    cuts = [g[0] for g in gaps]
    for bx in boxes:
        v = bx[1] if axis == "y" else bx[0]
        k = sum(1 for c in cuts if v > c)
        while len(bands) <= k:
            bands.append([])
        bands[k].append(bx)
    return [b for b in bands if b]


def _xycut_columns(lines: List[Line], page_w: float, page_h: float) -> int:
    """XY-Cut++ 兜底阅读顺序（P0-2）：没有竖分隔线时靠空白带切块、再切栏。

    为什么需要：`_detect_column_splits` 只认"近满页高、有碎像素的竖线"。
    用 Word/InDesign 排的纯空白双栏、以及图文混排的杂志页根本不存在这种线，
    旧逻辑会把左右栏按 y 交错读——这正是已知限制里那条"无分隔线的多栏仍可能串栏"。

    做法（与 OpenDataLoader 的 XY-Cut++ 同路，纯几何、不依赖模型）：
      1) 横向投影：找"整页宽都没有字"的水平空白带 → 把页切成若干块（block）；
      2) 块内竖向投影：找"块内没有字"的竖直空白带 → 把块切成栏（column）；
      3) 栏号按"块自上而下、栏自左而右"连续编号，排序键 (page, col, y) 即可得到阅读顺序。
    只调整 col，不动聚段与坐标，误判最多是把一块正文拆成两个 col（顺序仍自上而下）。
    """
    boxes = [(l.x0, l.y0, l.x1, l.y1) for l in lines if l.text.strip()]
    if len(boxes) < 10:
        return 1
    med_h = float(np.median([b[3] - b[1] for b in boxes])) or 20.0
    # 1) horizontal bands
    _, hgaps = _merge_iv([(b[1], b[3]) for b in boxes], max(med_h * 2.2, page_h * 0.035))
    # a line that physically crosses a candidate gap means it is NOT a page-wide break
    hgaps = [g for g in hgaps
             if not any(b[1] < g[0] + 1 and b[3] > g[1] - 1 and (b[2] - b[0]) > page_w * 0.55
                        for b in boxes)]
    bands = _split_by_gaps(boxes, hgaps, "y")
    if len(bands) < 1:
        return 1
    # 2) vertical gutters inside each band
    col_gap = max(med_h * 2.0, page_w * 0.035)
    plan = []
    for band in bands:
        _, vgaps = _merge_iv([(b[0], b[2]) for b in band], col_gap)
        keep = []
        for g in vgaps:
            left = [b for b in band if b[2] <= g[0] + 2]
            right = [b for b in band if b[0] >= g[1] - 2]
            # both sides must be real columns: >=2 lines, side by side vertically,
            # and neither side is itself full-width
            if len(left) >= 2 and len(right) >= 2:
                ly0 = min(b[1] for b in left); ly1 = max(b[3] for b in left)
                ry0 = min(b[1] for b in right); ry1 = max(b[3] for b in right)
                # 真并排：两栏在纵向上必须"同时存在"。这条挡住了
                # "标题在上、正文在下被 x 投影误当成两栏"的假切分。
                if min(ly1, ry1) - max(ly0, ry0) <= max(med_h * 1.5, 0.12 * (ly1 - ly0)):
                    continue
                lw = max(b[2] - b[0] for b in left)
                rw = max(b[2] - b[0] for b in right)
                if lw < page_w * 0.62 and rw < page_w * 0.62:
                    keep.append(g)
        plan.append(_split_by_gaps(band, keep, "x"))
    ncol = sum(len(p) for p in plan)
    if ncol <= 1:
        return 1
    base = 0
    index = {}
    for ln in lines:
        index.setdefault((round(ln.x0, 1), round(ln.y0, 1)), ln)
    for group in plan:
        for si, sub in enumerate(group):
            for b in sub:
                ln = index.get((round(b[0], 1), round(b[1], 1)))
                if ln is not None:
                    ln.col = base + si
        base += len(group)
    return ncol


def _parse_page_range(spec: str, total: int) -> set:
    """Parse '1,3-5' (1-based) into a set of 0-based page indices."""
    out = set()
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                for i in range(int(a), int(b) + 1):
                    if 1 <= i <= total:
                        out.add(i - 1)
            except ValueError:
                pass
        else:
            try:
                i = int(part)
                if 1 <= i <= total:
                    out.add(i - 1)
            except ValueError:
                pass
    return out


# ----------------------------------------------------------------------------- header/footer
def _norm_key(text: str) -> str:
    t = re.sub(r"[\d\s.,:; limiting\-—－]+", "", text)
    t = re.sub(r"[A-Za-z]+", "", t)
    return t.strip()


_HEADING_PAT = re.compile(
    r"^\s*(?:第\s*[一二三四五六七八九十百零〇\d]+\s*[章节篇部编卷讲]"
    r"|[一二三四五六七八九十]+\s*[、.．]"
    r"|(?:附录|附件|附表|附则)\s*[一二三四五六七八九十\d]*"
    r"|(?:目\s*录|前\s*言|序\s*言|引\s*言|概\s*述|说\s*明)\s*$)")


def _drop_header_footer(lines: List[Line], page_height: float, debug: bool = False) -> None:
    """Remove running headers/footers and page numbers, but never eat a heading.

    Rationale: a genuine running header is a SHORT line that repeats across pages
    while hugging the page edge and is NOT set larger than body text. A chapter
    title that merely happens to sit at the top of one page -- or one that is
    repeated but set distinctly larger -- is a heading, and is hoisted to the
    page top instead of being deleted (marker's "move, don't drop" policy).

    Three passes:
      1. isolated page numbers -> drop
      2. cross-page repeated edge lines -> drop unless set larger than body
      3. single-page large-type lines near the top -> elevate (keep)
    """
    from collections import defaultdict

    live = [ln for ln in lines if ln.text.strip()]
    heights = sorted(ln.y1 - ln.y0 for ln in live)
    med_h = heights[len(heights) // 2] if heights else 22.0

    by_page = defaultdict(list)
    for ln in live:
        by_page[ln.page].append(ln)

    # A line at the same height as another line in a DIFFERENT column is body
    # text on a multi-column page, never a running header: headers span the page
    # alone, while body columns always come in horizontal pairs. Computed before
    # any dropping so it reflects the original page layout.
    def has_column_peer(ln: Line, pool: List[Line]) -> bool:
        for o in pool:
            if o is ln:
                continue
            overlap = min(ln.y1, o.y1) - max(ln.y0, o.y0)
            if overlap > 0.5 * min(ln.y1 - ln.y0, o.y1 - o.y0):
                if o.x1 < ln.x0 or o.x0 > ln.x1:
                    return True
        return False

    peer_flag = {id(ln): has_column_peer(ln, items)
                 for _pg, items in by_page.items() for ln in items}

    # ---- 1. isolated page numbers -----------------------------------------
    for ln in live:
        s = ln.text.strip()
        if re.fullmatch(r"[-—－\s]*\d{1,4}[-—－\s]*", s):
            if ln.y1 > page_height * 0.88 or ln.y0 < page_height * 0.12:
                ln.drop = True

    # ---- 1b. single-page top-of-page running header ----------------------
    # Cross-page repetition needs >= 2 pages, so a one-page document carries no
    # repetition signal at all. Fall back to geometry: only the topmost line of
    # the page qualifies, and only if it sits inside the top margin, is not set
    # larger than body text, is short, looks nothing like a heading, and has no
    # column peer beside it.
    for _pg, items in by_page.items():
        alive = [l for l in items if not l.drop]
        if not alive:
            continue
        top = min(alive, key=lambda l: l.y0)
        s = top.text.strip()
        if (top.y0 < page_height * 0.045
                and (top.y1 - top.y0) <= med_h * 1.1
                and not _HEADING_PAT.match(s)
                and len(s) <= 40
                and not peer_flag.get(id(top))):
            top.drop = True
            if debug:
                print(f"[header] drop single-page top header: {s[:24]!r}")

    # ---- 2. recurring edge lines ------------------------------------------
    cands = []
    for ln in live:
        if ln.drop or peer_flag.get(id(ln)):
            continue
        top = ln.y0 < page_height * 0.10
        bottom = ln.y1 > page_height * 0.90
        if top or bottom:
            cands.append((ln, top, _norm_key(ln.text)))

    groups = defaultdict(list)
    for ln, top, key in cands:
        if key and len(key) <= 24:
            groups[(top, key)].append(ln)

    for (_top, _key), items in groups.items():
        pages = {it.page for it in items}
        if len(pages) < 2:
            continue
        big = [it for it in items if (it.y1 - it.y0) > med_h * 1.25]
        if len(big) * 2 >= len(items):
            # repeated, yet set larger than the body -> heading-like; keep
            for it in items:
                it.elevate = True
            if debug:
                print(f"[header] keep+hoist repeated large line: "
                      f"{items[0].text[:24]!r} ({len(pages)}p)")
        else:
            for it in items:
                it.drop = True
            if debug:
                print(f"[header] drop running line: {items[0].text[:24]!r} "
                      f"({len(pages)}p)")

    # ---- 3. single-page large type near the top ---------------------------
    for ln, top, _key in cands:
        if ln.drop or ln.elevate:
            continue
        if top and (ln.y1 - ln.y0) > med_h * 1.25:
            ln.elevate = True
            if debug:
                print(f"[header] keep+hoist heading: {ln.text[:24]!r}")


# ----------------------------------------------------------------------------- text page
def process_text_page(page, idx: int, force_ocr: bool, ocr, table_mode: str,
                      full_pages: set, debug: bool) -> Tuple[List[Line], List[Table]]:
    """DEPRECATED -- not called. Kept for reference only.

    This is the text-layer path (PyMuPDF text extraction + find_tables). It is
    intentionally disabled: the text layer of downloaded PDFs is untrusted.
    Provided tables are still a useful geometric hint, but nothing calls it.
    """
    lines: List[Line] = []
    tables: List[Table] = []
    if force_ocr:
        return process_scan_page(page, idx, ocr, table_mode, full_pages, debug)

    try:
        tab_bboxes = []
        if table_mode != "none":
            for t in page.find_tables():
                tab_bboxes.append(fitz.Rect(t.bbox))
    except Exception:
        tab_bboxes = []

    def in_table(rect) -> bool:
        return any(rect.intersects(tb) and
                   (rect & tb).get_area() > 0.4 * max(1.0, rect.get_area())
                   for tb in tab_bboxes)

    d = page.get_text("dict")
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            txt = "".join(sp.get("text", "") for sp in line.get("spans", []))
            if not txt.strip():
                continue
            x0, y0, x1, y1 = line["bbox"]
            lines.append(Line(idx, txt, x0, y0, x1, y1))

    for i, tb in enumerate(tab_bboxes):
        try:
            data = page.find_tables().tables[i].extract()
            rows = [[("" if c is None else str(c)) for c in row] for row in data]
        except Exception:
            rows = []
        lines = [ln for ln in lines if not (
            ln.x1 > tb.x0 and ln.x0 < tb.x1 and ln.y1 > tb.y0 and ln.y0 < tb.y1)]
        tables.append(Table(idx, tb.y0, tb.y1, rows, "pdf-text-layer"))

    if debug:
        print(f"[page {idx+1}] text-layer: {len(lines)} lines, {len(tables)} tables")
    return lines, tables


# ----------------------------------------------------------------------------- scan page
# --------------------------------------------------------------------------- 策略注册表
# 借鉴 myocr / omniparse 的分层与路由：把「OCR 引擎」和「表格还原」登记成
# 可按名字切换的策略。当前只有一套实现（rapidocr + ruled-grid→rapid-table），
# 但主流程不再写死类名——将来加 VLM 档 / 别的表格模型，只需 register，不动主流程。
OCR_STRATEGIES: dict = {}
TABLE_STRATEGIES: dict = {}
TABLE_CHAINS = {
    "auto": ("ruled-grid", "rapid-table"),
    "grid-only": ("ruled-grid",),
    "model-only": ("rapid-table",),
}


def register_ocr(name):
    def deco(fn):
        OCR_STRATEGIES[name] = fn
        return fn
    return deco


def register_table(name):
    def deco(fn):
        TABLE_STRATEGIES[name] = fn
        return fn
    return deco


@register_ocr("rapidocr")
def _ocr_rapidocr(ocr, img):
    """默认的本地 RapidOCR（PP-OCRv6）识别，返回带 quad/score 的 items。"""
    res = ocr(img)
    boxes = _as_list(getattr(res, "boxes", None))
    txts = _as_list(getattr(res, "txts", None))
    scores = _as_list(getattr(res, "scores", None))
    out = []
    for li, (box, txt) in enumerate(zip(boxes, txts)):
        if not str(txt).strip():
            continue
        sc = 0.0
        if li < len(scores):
            try:
                sc = float(scores[li])
            except (TypeError, ValueError):
                sc = 0.0
        out.append({"text": str(txt), "quad": box, "score": sc})
    return out


def _run_ocr(ocr, img, strategy="rapidocr"):
    fn = OCR_STRATEGIES.get(strategy) or OCR_STRATEGIES["rapidocr"]
    return fn(ocr, img)


# --------------------------------------------------------------------------- 三层流水线
def _preprocess_page(page, idx, debug, render_dpi, deskew_mode: str = "auto",
                     orient_mode: str = "auto", ocr=None, forced_rot=None):
    """层一：渲染 + 图像层预处理（整页方向、歪斜纠偏、印章涂白）。

    返回 (img, ph, pw, stamp_regions, skew, rot)。rot 为顺时针摆正角度（0/90/180/270），
    转 90/270 时 ph/pw 已交换——后续所有坐标都在摆正后的图里量。
    """
    img = _render(page, dpi=render_dpi)
    rot = 0
    orient_info: dict = {}
    # 整页方向放在最前面：侧放/倒置的页先摆正，后面的纠偏、框线检测、表格裁剪
    # 才是在"字是横的"这个前提上工作。retry 那一遍传 forced_rot 沿用首遍结论，
    # 不重复探测（同一页方向不会因为换了 dpi 就变）。
    if forced_rot is not None:
        try:
            rot = int(forced_rot) % 360
            rot = rot if rot in (0, 90, 180, 270) else 0
        except (TypeError, ValueError):
            rot = 0
    elif ocr is not None and orient_mode not in ("off", "0", "no", "none"):
        try:
            rot, orient_info = orient.detect(img, ocr, debug=debug, mode=orient_mode)
            if rot:
                print(f"[page {idx+1}] rotated {rot}deg to upright "
                      f"(base={orient_info.get('base')} best={orient_info.get('r%d' % rot)})",
                      flush=True)
        except Exception as e:
            # 方向判不了只是不转，不能把整页转换弄挂；留痕便于 --orient off 复现
            print(f"[page {idx+1}] orient skipped: {e}")
            rot = 0
    if rot:
        img = orient.rotate_quarter(img, rot)
    ph, pw = img.shape[:2]
    skew = 0.0
    # 歪斜纠偏：后面所有检测（表格框线、表格裁剪、文字行、底纹判定）
    # 都假设文字是水平的，先摆正再检测，误差不会一路传下去。
    try:
        img, skew = deskew.maybe_deskew(img, deskew_mode)
        if skew and debug:
            print(f"[page {idx+1}] deskew {skew:+.2f}deg")
    except Exception as e:
        # 纠偏失败不该毁掉整页转换，但必须留痕（--deskew off 可复现）
        print(f"[page {idx+1}] deskew skipped: {e}")
        skew = 0.0
    stamp_regions: List[dict] = []
    # 默认不涂白：实测某公章下压着一条水平清晰的具体日期文字，
    # 正是「备案日期」取值；涂白等于删真数据。环形残字交给行级判据处理。
    if deco_filter is not None and getattr(deco_filter, "WHITEN_STAMPS", False):
        try:
            img, stamp_regions = deco_filter.whiten_red_stamps(img)
            if skew:
                stamp_regions = [
                    dict(s, box=deskew.rotate_box(s["box"], skew, (pw, ph)))
                    if isinstance(s, dict) and s.get("box") else s
                    for s in stamp_regions]
        except Exception as e:
            if debug:
                print(f"[page {idx+1}] stamp whiten failed: {e}")
    return img, ph, pw, stamp_regions, skew, rot


def _filter_deco(raw_items, img, debug, idx):
    """层三后处理的一部分：装饰层过滤。返回 (kept, deco_stats)。"""
    if deco_filter is None or not raw_items:
        return raw_items, {}
    try:
        ann = deco_filter.annotate(raw_items, img)
        return deco_filter.filter_items(ann)
    except Exception as e:
        if debug:
            print(f"[page {idx+1}] deco filter failed: {e}")
        return raw_items, {}


@register_table("ruled-grid")
def _table_ruled_grid(crop, cres, debug, idx, bi):
    """框线定行策略：印刷框线 → 行列 → OCR 行落格。失败返回 None。"""
    if table_grid is None or cres is None:
        return None
    citems = []
    for b, t, sc in zip(_as_list(getattr(cres, "boxes", None)),
                        _as_list(getattr(cres, "txts", None)),
                        _as_list(getattr(cres, "scores", None))):
        if not str(t).strip():
            continue
        try:
            fsc = float(sc)
        except (TypeError, ValueError):
            fsc = 0.0
        citems.append({"text": str(t), "quad": b, "score": fsc})
    if not citems:
        return None
    gitems = citems
    if deco_filter is not None:
        try:
            gitems, _cs = deco_filter.filter_items(deco_filter.annotate(citems, crop))
        except Exception:
            gitems = citems
    try:
        ginfo = table_grid.reconstruct(crop, gitems, debug=debug)
    except Exception as e:
        if debug:
            print(f"[page {idx+1}] grid rebuild failed: {e}")
        return None
    if ginfo and ginfo["rows"]:
        if debug:
            print(f"[page {idx+1}] table {bi}: ruled-grid "
                  f"{ginfo['n_rows']}x{ginfo['n_cols']} assigned={ginfo['assigned']} "
                  f"rescued={ginfo.get('rescued', 0)}")
        return ginfo["rows"]
    return None


@register_table("rapid-table")
def _table_rapid_table(cpath, cres, debug, idx, bi):
    """表格模型策略：SLANETPlus 出结构。框线策略失败时才用。"""
    if cres is None:
        return None
    try:
        from rapid_table import RapidTable, RapidTableInput, ModelType
        if not hasattr(process_scan_page, "_rt"):
            process_scan_page._rt = RapidTable(
                RapidTableInput(model_type=ModelType.SLANETPLUS))
        ocr_res = [(getattr(cres, "boxes", None),
                    getattr(cres, "txts", None),
                    getattr(cres, "scores", None))]
        out = process_scan_page._rt(cpath, ocr_results=ocr_res)
        htmls = _as_list(getattr(out, "pred_htmls", None))
        return html_to_rows(htmls[0]) if htmls else []
    except Exception as e:
        if debug:
            print(f"[page {idx+1}] table {bi} failed: {e}")
        return None


def process_scan_page(page, idx: int, ocr, table_mode: str, full_pages: set,
                      debug: bool, borderless: bool = True,
                      render_dpi: int = CANON_DPI,
                      ocr_strategy: str = "rapidocr",
                      table_strategy: str = "auto",
                      deskew_mode: str = "auto",
                      orient_mode: str = "auto",
                      forced_rot=None) -> Tuple[List[Line], List[Table]]:
    # 层一：渲染 + 图像预处理
    img, ph, pw, stamp_regions, skew, rot = _preprocess_page(
        page, idx, debug, render_dpi, deskew_mode,
        orient_mode=orient_mode, ocr=ocr, forced_rot=forced_rot)
    # 页级旁路信息（沿用 last_deco 的写法，避免改返回值结构影响所有调用方）
    process_scan_page.last_skew = skew
    process_scan_page.last_rot = rot
    lines: List[Line] = []
    tables: List[Table] = []
    table_boxes: List[Tuple[int, int, int, int]] = []
    deco_stats: dict = {}

    if table_mode == "full" or idx in full_pages:
        table_boxes = [(0, 0, pw, ph)]
    elif table_mode == "auto":
        table_boxes = _detect_table_boxes(img)
        # 流程图常被投影法误判为表格（框线看着像 4 行 1 列）。
        # 用矢量形状特征把这类区域交还给图形截图流水线。
        if figure_detect is not None and table_boxes:
            try:
                table_boxes = figure_detect.reject_figure_table_boxes(
                    page, table_boxes, debug=debug)
            except Exception:
                pass

    if ocr is None:
        raise RuntimeError("rapidocr unavailable")

    # 层二：OCR（策略可切）
    raw_items = _run_ocr(ocr, img, ocr_strategy)
    # 层三：装饰层过滤（在全页尺度上判定：角度对不齐 / 墨色浅 / 彩色不成行）
    raw_items, deco_stats = _filter_deco(raw_items, img, debug, idx)
    if deco_stats:
        deco_stats["stamps"] = stamp_regions

    def in_table_box(x0, y0, x1, y1):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in table_boxes)

    for it in raw_items:
        x0, y0, x1, y1 = (it.get("box") or _quad_box(it["quad"]))
        if in_table_box(x0, y0, x1, y1):
            continue
        # 不可见字符（软连字符/零宽空格/双向控制符）先剔掉：它们会打断
        # "整行纯数字等于页码"这类整行判定，也会让相同文字比对失败。
        txt = para_rules.strip_invisible(it["text"])
        if not txt.strip():
            continue
        lines.append(Line(idx, txt, x0, y0, x1, y1, score=it["score"]))

    if table_boxes:
        import cv2
        tmpdir = tempfile.gettempdir()
        chain = TABLE_CHAINS.get(table_strategy, TABLE_CHAINS["auto"])
        for bi, (bx0, by0, bx1, by1) in enumerate(table_boxes):
            crop = img[by0:by1, bx0:bx1]
            if crop.size == 0:
                continue
            cpath = os.path.join(tmpdir, f"_p2w_t_{idx}_{bi}.png")
            cv2.imwrite(cpath, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            rows: List[List[str]] = []
            source = "rapid_table"
            cres = None
            try:
                cres = ocr(cpath)
            except Exception as e:
                if debug:
                    print(f"[page {idx+1}] table {bi} ocr failed: {e}")
            # 按注册策略链逐个尝试，先成功的采纳（默认框线定行 → 表格模型兜底）
            for sname in chain:
                fn = TABLE_STRATEGIES.get(sname)
                if fn is None:
                    continue
                got = (fn(crop, cres, debug, idx, bi) if sname == "ruled-grid"
                       else fn(cpath, cres, debug, idx, bi))
                if got:
                    rows = got
                    source = sname
                    break
            tables.append(Table(idx, by0, by1, rows, source,
                                x0=bx0, x1=bx1))

    # ------------------------------------------------------------------ borderless
    # Tables printed WITHOUT ruling lines are invisible to the line-projection
    # detector above, so they used to leak into the body as loose lines. Detect
    # them by geometry (cell-gap vs. word-gap), rebuild the grid, and pull the
    # contributing OCR lines out of the paragraph stream.
    if borderless and btable is not None and table_mode == "auto" and lines:
        rows_all = btable.group_ocr_rows(
            [(l.text, l.x0, l.y0, l.x1, l.y1) for l in lines])
        # Row height must come from the GROUPED rows, not from raw OCR boxes:
        # table cells produce tall boxes (merged ascender/descender), which
        # inflates the median and lets a body line glue onto the table cluster.
        row_h = (float(np.median([y1 - y0 for _s, y0, y1 in rows_all]))
                 if rows_all else 22.0) or 22.0
        by_key = {(round(l.x0, 1), l.text): l for l in lines}
        for cl in _cluster_rows(rows_all, row_h):
            if not btable.looks_like_table(cl):
                continue
            trows, tscore, tmeta = btable.recon_borderless_table(cl, min_score=0.60)
            if not trows or len(trows) < 3:
                if debug:
                    print(f"[page {idx+1}] borderless rejected: score={tscore:.3f} "
                          f"meta={tmeta}")
                continue
            used = set()
            for spans, _ry0, _ry1 in cl:
                if len(spans) < 2:
                    continue
                for txt, x0, _x1 in spans:
                    ln = by_key.get((round(x0, 1), txt))
                    if ln is not None:
                        used.add(id(ln))
            if len(used) < 4:            # too little evidence -> keep as text
                continue
            # Region = only the lines that actually fed the table. Using the
            # whole cluster would sweep neighbouring body lines into the box,
            # which later makes the verify pass skip real text.
            fed = [l for l in lines if id(l) in used]
            lines[:] = [l for l in lines if id(l) not in used]
            y_top = min(l.y0 for l in fed)
            y_bot = max(l.y1 for l in fed)
            x_left = min(l.x0 for l in fed)
            x_right = max(l.x1 for l in fed)
            tables.append(Table(idx, y_top, y_bot, trows, "borderless-recon",
                                x0=x_left, x1=x_right))
            if debug:
                print(f"[page {idx+1}] borderless table: {len(trows)}x{tmeta['k']} "
                      f"score={tscore:.3f} grid={tmeta['grid']}")

    # ------------------------------------------------------- column splitting
    # Multi-column pages used to interleave the columns because blocks were
    # ordered purely by y. Detect gutters and tag each line with its column so
    # ordering becomes (page, column, y).
    splits = _validate_splits(_detect_column_splits(img), lines)
    _assign_columns(lines, splits)
    if not splits:
        nc = _xycut_columns(lines, float(pw), float(ph))
        if debug and nc > 1:
            print(f"[page {idx+1}] xy-cut fallback: {nc} reading-order columns")
    if debug and splits:
        print(f"[page {idx+1}] columns={len(splits)+1} splits="
              f"{[round(s) for s in splits]}")

    if debug:
        print(f"[page {idx+1}] scan: {len(lines)} lines, {len(tables)} tables, {len(table_boxes)} regions")
        if deco_stats and any(deco_stats.get(k) for k in ("rot", "pale", "seal")):
            print(f"[page {idx+1}] deco removed: rot={deco_stats.get('rot', 0)} "
                  f"pale={deco_stats.get('pale', 0)} seal={deco_stats.get('seal', 0)} "
                  f"skew={deco_stats.get('skew', 0)} ink={deco_stats.get('ink_gray', 0)}")
        if render_dpi != CANON_DPI:
            print(f"[page {idx+1}] rendered at {render_dpi}dpi, coords scaled to {CANON_DPI}dpi space")
    # 坐标归一（见 CANON_DPI 注释）
    if render_dpi != CANON_DPI:
        k = float(CANON_DPI) / float(render_dpi)
        for ln in lines:
            ln.x0 *= k; ln.x1 *= k; ln.y0 *= k; ln.y1 *= k
        for tb in tables:
            tb.x0 *= k; tb.x1 *= k; tb.y0 *= k; tb.y1 *= k
    process_scan_page.last_deco = deco_stats
    return lines, tables


def _mean_score(ls: List[Line]) -> float:
    return sum(l.score for l in ls) / max(1, len(ls))


def _retry_verdict(old_ls, old_ts, new_ls, new_ts):
    """重试那一遍值不值得采纳（宁可不动，也不许越修越差）。

    实测教训：无框表在 400dpi 下偶尔重建失败，单元格文字会漏成正文行——
    这种"重试反而更糟"必须拦住，否则页面级回落的收益被表格崩坏抵消。
    三个否决条件：表格少了 / 行数暴涨（多半是表体泄漏）/ 平均置信度没升。
    """
    if len(new_ts) < len(old_ts):
        return False, f"tables {len(old_ts)} -> {len(new_ts)}"
    if len(new_ls) > len(old_ls) * 1.35:
        return False, f"lines {len(old_ls)} -> {len(new_ls)} (table leak?)"
    if _mean_score(new_ls) + 0.01 < _mean_score(old_ls):
        return False, f"mean score {_mean_score(old_ls):.3f} -> {_mean_score(new_ls):.3f}"
    return True, ""


# ----------------------------------------------------------------------------- post-processing


def _cell_text(row) -> str:
    return "".join(str(c) for c in row if c).strip()


def _rows_similar(a, b) -> float:
    """0..1 similarity between two table rows (used to spot a repeated header)."""
    import difflib
    ta, tb = _cell_text(a), _cell_text(b)
    if not ta or not tb:
        return 0.0
    return difflib.SequenceMatcher(None, ta, tb).ratio()


# 页脚噪声行（借鉴 Snap2Excel-PP src/pdf_merge.h 的 isPageNoiseRow）：系统导出的表
# 常把页码、打印信息塞进表格最后一行或续页第一行。只认明确的写法，拿不准就当数据行。
_KEEP_ROW_RX = re.compile(r"合计|小计|总计|共计")
_NOISE_ROW_RXS = [
    re.compile(r"^第\s*\d{1,4}\s*页(\s*[/,，]?\s*共\s*\d{1,4}\s*页)?$"),
    re.compile(r"^第\s*\d{1,4}\s*页\s*共\s*\d{1,4}\s*页$"),
    re.compile(r"^共\s*\d{1,4}\s*页\s*第\s*\d{1,4}\s*页$"),
    re.compile(r"^\d{1,4}\s*/\s*\d{1,4}$"),
    re.compile(r"^page\s*\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I),
    re.compile(r"^(打印|导出|生成)(日期|时间)\s*[:：]"),
    re.compile(r"^(验真码|防伪码|校验码)\s*[:：]?\s*[0-9A-Za-z\-]{6,}$"),
]


def _is_page_noise_row(row) -> bool:
    """这一行是不是混进表格的页脚/页码（不是数据）。

    「合计/小计/总计」永不动——它们看起来像页脚，其实是表的最后一行数据。
    拿不准时当数据行：多留一行顶多是脏，删一行就是丢数据。
    """
    s = re.sub(r"\s+", " ", _cell_text(row)).strip()
    if not s or _KEEP_ROW_RX.search(s):
        return False
    return any(rx.match(s) for rx in _NOISE_ROW_RXS)


def _lcs_len(a: str, b: str) -> int:
    """最长公共子序列长度（码点级）。OCR 噪声是零星一两字错，LCS 比整串相等耐噪。"""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]


def _header_similar(a, b) -> float:
    """两行作表头比对时的相似度：按列逐格比，取"对上的列占比"。

    拼成一整串再比会把"哪一列对不上"糊掉：表头里重排/加列时整串相似度骤降，
    逐格比则只扣掉真正对不上的那几列（对齐列阈值 0.72，容 1 字 OCR 噪声）。
    """
    na = [re.sub(r"\s+", "", str(c)) for c in a]
    nb = [re.sub(r"\s+", "", str(c)) for c in b]
    while na and not na[-1]:
        na.pop()
    while nb and not nb[-1]:
        nb.pop()
    if not na or not nb:
        return 0.0
    m = max(len(na), len(nb))
    hit = 0
    for ca, cb in zip(na, nb):
        if not ca and not cb:
            hit += 1
        elif ca and cb and _lcs_len(ca, cb) >= 0.72 * max(len(ca), len(cb)):
            hit += 1
    return hit / float(m)


def _is_repeated_header(head_rows, row) -> bool:
    """row 是不是上一表表头的复现（续页重印表头）。表头最多算前两行。"""
    for h in head_rows[:2]:
        if _header_similar(h, row) >= 0.60 or _rows_similar(h, row) >= 0.72:
            return True
    return False


def _merge_cross_page_tables(blocks: List[Block], page_h: float, page_w: float):
    """跨页表合并（P0-3）。

    旧行为：下一页的表头 + 上一页的表体是两个独立表，用户得手工拼。
    判据（全部成立才合并，宁可少合不可错合）：
      * 两个表块在阅读顺序里紧邻（中间没有任何正文块）；
      * 页面相邻，且上一表贴页底（底边 > 86% 页高）、下一表贴页顶（顶边 < 16% 页高）；
      * 列数相同（>=2），左右边界偏差 < 5% 页宽。
    合并时对续页的行做三种清理（借鉴 Snap2Excel-PP src/pdf_merge.h）：
      * 页脚噪声行（页码「第x页/共x页」「N/M」、打印日期/验真码）弃掉；
        「合计/小计/总计」永不动——那看着像页脚，其实是表的最后一行数据；
      * 重复表头：与上一表表头逐列比对（LCS 码点，容 1 字 OCR 噪声，>=60% 列对上），
        最多往下连跳 3 行（多行表头：大标题一行 + 列名一行）；
      * 上一表末尾粘着的噪声行也在合并前清掉，别让它夹在两页数据中间。

    返回 (合并后的块列表, 合并了几处)。注意：旧版只返回计数、丢掉新列表，
    导致续页那张表既"被并进去"又"还留在原位"，成稿里同一批平台名录出现两遍。
    """
    out: List[Block] = []
    merged = 0
    i = 0
    n = len(blocks)
    while i < n:
        b = blocks[i]
        if b.kind == "table" and b.rows:
            while i + 1 < n:
                nx = blocks[i + 1]
                if not (nx.kind == "table" and nx.rows and nx.page == b.page + 1):
                    break
                ncol_b = max(len(r) for r in b.rows)
                ncol_n = max(len(r) for r in nx.rows)
                if ncol_b != ncol_n or ncol_b < 2:
                    break
                if not (b.y1 >= page_h * 0.86 and nx.y0 <= page_h * 0.16):
                    break
                if abs(b.x0 - nx.x0) > page_w * 0.05 or abs(b.x1 - nx.x1) > page_w * 0.05:
                    break
                head = [r for r in b.rows if r]
                rows = [list(r) for r in nx.rows]
                # 续页头部：噪声行与重复表头（最多看前 4 行，连跳最多 3 行）
                skip = 0
                for k in range(min(4, len(rows))):
                    if _is_page_noise_row(rows[k]) or (
                            k < 3 and _is_repeated_header(head, rows[k])):
                        skip = k + 1
                    else:
                        break
                # 续页尾部：页脚噪声行（页码常被并进最后一行）
                end = len(rows)
                while end > skip and _is_page_noise_row(rows[end - 1]):
                    end -= 1
                add = rows[skip:end]
                if not add:
                    break
                # 上一表末尾粘着的噪声行：合并前清掉（至少留一行，不能把表清空）
                while len(b.rows) > 1 and _is_page_noise_row(b.rows[-1]):
                    b.rows.pop()
                width = max(len(r) for r in b.rows)
                for r in add:
                    r = list(r) + [""] * (width - len(r))
                    b.rows.append(r[:width])
                b.y1 = nx.y1
                merged += 1
                i += 1          # consume the continuation table
            out.append(b)
            i += 1
            continue
        out.append(b)
        i += 1
    return out, merged


_H_PATTERNS = [
    (re.compile(r"^第\s*[一二三四五六七八九十百零〇\d]+\s*[章篇部编卷]"), 1),
    (re.compile(r"^第\s*[一二三四五六七八九十百零〇\d]+\s*[节]"), 2),
    (re.compile(r"^[一二三四五六七八九十]+\s*[、．.]\s*\S"), 2),
    (re.compile(r"^[（(]\s*[一二三四五六七八九十]+\s*[）)]"), 3),
    (re.compile(r"^\d+\s*\.\s*\d+"), 3),
    (re.compile(r"^\d+\s*[、．.]\s*\S"), 4),
]


def _grade_headings(blocks: List[Block], med_h: float) -> int:
    """标题分级（P1-1）：字号比 + 编号样式 → Heading 1..4，让 Word 有大纲导航。

    四条同时成立才算标题：单行段落、≤30 字、无句末标点、且（字号明显大于正文 或 命中编号样式）。
    这样"强调句"和"编号列表项"不会被误升成标题；宁可少判，不制造假大纲。
    """
    graded = 0
    for b in blocks:
        # elevated 的块是"页首大字号行没被当页眉删掉"保留下来的，正是章标题
        # 出现的形态（如"第一章 总则"），必须参与分级；原来这里 skip 掉了它们，
        # 导致章标题永远拿不到 Heading 1。
        if b.kind != "para" or not b.text:
            continue
        t = b.text.strip()
        if len(t) > 30 or _TERM_PUNCT.search(t):
            continue
        ratio = (b.h / med_h) if med_h > 0 else 1.0
        vis = 1 if ratio >= 1.85 else 2 if ratio >= 1.5 else 3 if ratio >= 1.28 else 0
        num = 0
        for rx, lv in _H_PATTERNS:
            if rx.match(t):
                num = lv
                break
        lv = 0
        if num and num <= 3:
            # 第X章 / 第X节 / 一、 / （一） / 1.1 在中文公文里就是层级标记，字号正常也认；
            # "1." 这类和列表项太像，必须字号更大才算（下面 num==4 分支）。
            lv = min(num, vis) if vis else num
        elif num == 4 and vis:
            lv = 4
        elif vis:
            lv = vis
        if lv:
            b.level = lv
            graded += 1
    return graded


# ----------------------------------------------------------------------------- page cache
def _cache_tag(args) -> str:
    # v5: 新增整页方向校正（rot），方向开关与结果会改变 OCR 输出，必须进 tag（v4 缓存不可复用）
    return (f"v5-dpi{args.dpi}-{args.table_mode}-"
            f"{'nobl' if args.no_borderless else 'bl'}-"
            f"{'small' if args.fast_ocr else 'medium'}-r{args.retry_low_score:g}-"
            f"o{getattr(args, 'ocr_strategy', 'rapidocr')}-t{getattr(args, 'table_strategy', 'auto')}-"
            f"ds{getattr(args, 'deskew', 'auto')}-or{getattr(args, 'orient', 'auto')}")


def _cache_path(cache_dir: str, idx: int, tag: str) -> str:
    return os.path.join(cache_dir, f"p{idx:03d}-{tag}.json")


def _save_page_cache(cache_dir: str, idx: int, tag: str, lines: List[Line], tables: List[Table],
                     rot: int = 0, skew: float = 0.0):
    try:
        os.makedirs(cache_dir, exist_ok=True)
        payload = {
            "tag": tag,
            # 摆正角度必须随行/表一起落盘：缓存命中的页不走预处理，
            # 不带这两个数的话，底稿坐标是摆正后的、预览却按原页画，叠加层整体错位。
            "rot": int(rot or 0), "skew": float(skew or 0.0),
            "lines": [{"t": l.text, "x0": l.x0, "y0": l.y0, "x1": l.x1, "y1": l.y1,
                       "s": l.score, "c": l.col, "rt": l.retried} for l in lines],
            "tables": [{"x0": t.x0, "x1": t.x1, "y0": t.y0, "y1": t.y1,
                        "rows": t.rows, "src": t.source} for t in tables],
        }
        with open(_cache_path(cache_dir, idx, tag), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception:
        pass


def _load_page_cache(cache_dir: str, idx: int, tag: str):
    p = _cache_path(cache_dir, idx, tag)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("tag") != tag:
            return None
        lines = [Line(idx, x["t"], x["x0"], x["y0"], x["x1"], x["y1"],
                       score=x.get("s", 0.0), col=x.get("c", 0), retried=x.get("rt", False))
                 for x in d.get("lines", [])]
        tables = [Table(idx, t["y0"], t["y1"], t.get("rows") or [], t.get("src") or "",
                        x0=t.get("x0", 0.0), x1=t.get("x1", 0.0))
                  for t in d.get("tables", [])]
        return lines, tables, int(d.get("rot") or 0), float(d.get("skew") or 0.0)
    except Exception:
        return None


# ----------------------------------------------------------------------------- paragraphs


def _merge_two_passes(old_ls: List[Line], new_ls: List[Line],
                      old_ts: List[Table], new_ts: List[Table]):
    """两遍 OCR 合并（页面级置信度回落的核心）。

    以高分辨率那遍为骨架逐行取优：新行默认用新的，但若旧行置信度明显更高就换回旧文本
    （高 dpi 不是绝对更好——细笔画有时被重采样糊掉）。旧行只在"与新行不重叠 + 置信度 ≥0.95"
    时补入，避免把低 dpi 的噪声带回来。
    返回 (lines, tables, 采纳条数)。
    """
    def ov(a: Line, b: Line) -> float:
        inter = min(a.x1, b.x1) - max(a.x0, b.x0)
        if inter <= 0:
            return 0.0
        return inter / max(1.0, min(a.x1 - a.x0, b.x1 - b.x0))

    used = set()
    adopted = 0
    for ln in new_ls:
        ln.retried = True
        best, best_ov = -1, 0.0
        for j, ol in enumerate(old_ls):
            if j in used:
                continue
            cy_gap = abs((ln.y0 + ln.y1) / 2 - (ol.y0 + ol.y1) / 2)
            if ov(ln, ol) >= 0.5 and cy_gap <= 0.6 * max(ln.y1 - ln.y0, ol.y1 - ol.y0, 1.0):
                if ov(ln, ol) > best_ov:
                    best, best_ov = j, ov(ln, ol)
        if best >= 0:
            used.add(best)
            ol = old_ls[best]
            if ol.score > ln.score + 0.02 and ol.text.strip():
                ln.text, ln.score = ol.text, ol.score
                adopted += 1
    for j, ol in enumerate(old_ls):
        # 回补 old 独有的行：不能按 0.95 卡分数。实测「02日」压在章上，
        # 高 DPI 重试那遍读不到、300dpi 那遍读到但只有 0.86——旧阈值会把它
        # 静默删掉。只要文本有效且没被任何新行覆盖，就一律回补，低置信
        # 交给 audit 标记复核，绝不在合并阶段丢字。
        if j in used or not ol.text.strip():
            continue
        # "被覆盖"必须同时看横向重叠**和纵向邻近**：只看横向重叠会把同一列、
        # 不同高度的行当成重复（实测把一行 13 位编号当成"备案日期"那行覆盖了）。
        def covered(nl, ol=ol):
            if ov(ol, nl) < 0.3:
                return False
            cy = abs((ol.y0 + ol.y1) / 2 - (nl.y0 + nl.y1) / 2)
            return cy <= 0.6 * max(ol.y1 - ol.y0, nl.y1 - nl.y0, 1.0)
        if any(covered(nl) for nl in new_ls):
            continue
        ol.retried = True
        new_ls.append(ol)
        adopted += 1
    return new_ls, new_ts, adopted
_TERM_PUNCT = re.compile(r"[。！？；：!?;:…]\s*$")


def _h_overlap_ratio(a: Line, b: Line) -> float:
    """Horizontal intersection as a fraction of the narrower line's width.

    Replaces the old "abs(left_edge difference) < threshold" test, which breaks
    on justified text and on centred matter: two lines can share almost no left
    edge yet obviously belong to the same visual column.
    """
    inter = min(a.x1, b.x1) - max(a.x0, b.x0)
    if inter <= 0:
        return 0.0
    narrow = min(a.x1 - a.x0, b.x1 - b.x0)
    return inter / max(1.0, narrow)


def _reading_order(lines: List[Line], med_h: float) -> List[Line]:
    """同一视觉行内的碎片按 x 排（先左后右），再逐行往下。

    为什么需要：右对齐的编号/日期常被 OCR 拆成"值在左、标签在右"的两块，两块
    y0 只差几个像素，直接按 y0 排序就会把顺序颠倒（实测备案号会排成
    "（某地名）网械销售备字（某年）第 / 备案号： / 编号末段"）。
    """
    items = sorted(lines, key=lambda l: (l.page, l.col, l.y0, l.x0))
    tol = max(6.0, med_h * 0.45)
    out: List[Line] = []
    i = 0
    while i < len(items):
        j = i
        row = [items[i]]
        while (j + 1 < len(items)
               and items[j + 1].page == items[i].page
               and items[j + 1].col == items[i].col
               and abs(items[j + 1].y0 - items[i].y0) <= tol):
            j += 1
            row.append(items[j])
        out.extend(sorted(row, key=lambda l: l.x0))
        i = j + 1
    return out


def _mode_of(values: List[float], tol: float = 0.12, min_n: int = 3) -> Optional[float]:
    """一组正数的众数：按相对容差聚类，取最大簇的中位数。

    样本不足就返回 None，让调用方回退到全局阈值。借鉴 pdfsyntax 的做法——
    阈值来自文档自身统计，而不是写死的常量；但少行页统计不稳，必须留回退。
    """
    vals = sorted(float(v) for v in values if v and v > 0)
    if len(vals) < min_n:
        return None
    best: List[float] = []
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[j] - vals[i] <= max(1.0, vals[i] * tol):
            j += 1
        cluster = vals[i:j]
        if len(cluster) > len(best):
            best = cluster
        i = j
    return float(np.median(best)) if best else None


def _page_typography(lines: List[Line], global_h: float) -> Dict[int, Dict[str, float]]:
    """按页统计排版众数（行高 / 行距 / 左边界），取代全局常量。

    思路来自 desgeeko/pdfsyntax：字号、行距、字宽都应该从**这份文档自己**
    统计出来。这里只取三样能直接用于断行的量：
      - h      : 行高众数（OCR 框高度）
      - pitch  : 同列相邻行的 y0 差众数（真正的行距，比行高稳定）
      - left   : 行左边界众数（判首行缩进用）
    每页样本不够就整页不写入，调用方回退到全局阈值——少行页众数不稳，
    宁可维持老行为，不许它把段落合错。
    """
    by_page: Dict[int, List[Line]] = {}
    for ln in lines:
        by_page.setdefault(ln.page, []).append(ln)
    out: Dict[int, Dict[str, float]] = {}
    for pg, ls in by_page.items():
        hs = [l.y1 - l.y0 for l in ls]
        h_mode = _mode_of(hs, min_n=6)
        pitches: List[float] = []
        for a, b in zip(ls, ls[1:]):
            if a.col != b.col or b.page != a.page:
                continue
            d = b.y0 - a.y0
            if 0.3 * global_h <= d <= 3.0 * global_h:
                pitches.append(d)
        p_mode = _mode_of(pitches, min_n=8)
        if p_mode is None and pitches:
            # 众数样本不足（少行页）时用中位数，而不是"行高 × 1.22"的换算：
            # 实测 9.5pt 正文配 21 磅行距时实际行距是行高的 2 倍，换算值偏小一半，
            # 会把正常的段内折行判成"跨段"。
            p_mode = float(np.median(pitches))
        lefts = [l.x0 for l in ls]
        l_mode = _mode_of(lefts, tol=0.08, min_n=6)
        if h_mode is None and p_mode is None:
            continue
        out[pg] = {"h": h_mode or global_h,
                   "pitch": p_mode or (global_h * 1.65 / 1.35),
                   "left": l_mode if l_mode is not None else float(np.median(lefts))}
    return out


def _right_edge_map(lines: List[Line]) -> Dict[Any, float]:
    """按 (页, 栏) 统计版心右边界。

    "行尾是否顶满版心"是判断自然折行 / 段末行最可靠的信号。但直接取全页 x1 的
    高分位会被**落款、右对齐编号、超宽英文行**撑大（实测把 0.90 压到 0.78，
    正文折行全被判成段末）。所以先按左边界众数筛出"从正文左边界起行"的那些行，
    再在它们里面取 75 分位；筛不出足够样本时才退回全页。
    """
    groups: Dict[Any, List[Line]] = {}
    for ln in lines:
        groups.setdefault((ln.page, ln.col), []).append(ln)
    out: Dict[Any, float] = {}
    for key, ls in groups.items():
        hs = [l.y1 - l.y0 for l in ls]
        h_med = float(np.median(hs)) if hs else 1.0
        lefts = [l.x0 for l in ls]
        l_ref = _mode_of(lefts, tol=0.05, min_n=2)
        if l_ref is None:
            l_ref = float(np.median(lefts))
        tol = max(24.0, 1.2 * h_med)
        body = [l.x1 for l in ls if abs(l.x0 - l_ref) <= tol]
        if len(body) < 2:
            body = [l.x1 for l in ls]
        try:
            edge = float(np.percentile(body, 75))
        except Exception:
            edge = float(max(body))
        out[key] = edge
    return out


def lines_to_paragraphs(lines: List[Line], median_height: float) -> List[Block]:

    """Merge OCR lines into paragraphs.

    Two geometric indicators (as marker does for in-line fragments, transposed
    to the vertical merge direction):
      * vertical gap ratio  -- gap / median line height, must stay small;
      * horizontal overlap  -- shared x-span / narrower width, must stay high.

    Plus an indent test relative to the **previous line** (not the page's left
    margin): form continuations stop at the value column and would otherwise be
    mistaken for an indented new paragraph.

    The final verdict is delegated to para_rules.should_merge, which layers
    punctuation / heading / signature / ASCII-boundary rules on top of geometry.
    """
    usable = [ln for ln in lines if not ln.drop and ln.text.strip()]
    if not usable:
        return []
    usable = _reading_order(usable, median_height)
    # 每页自己的排版众数；样本不足的页不在表内，自动回退全局中位行高。
    # 回退值换算成"行距众数"口径，等价于老代码的 pitch_ratio < 1.65。
    typo = _page_typography(usable, median_height)
    right_edge = _right_edge_map(usable)
    blocks: List[Block] = []
    cur: List[Line] = []

    def flush():
        if not cur:
            return
        txt = para_rules.clean_cjk_spaces(para_rules.join_parts([x.text for x in cur]))
        if txt:
            hs = [x.y1 - x.y0 for x in cur]
            blocks.append(Block(cur[0].y0, "para", txt, page=cur[0].page,
                                col=cur[0].col, elevated=cur[0].elevate,
                                x0=min(x.x0 for x in cur), x1=max(x.x1 for x in cur),
                                y1=max(x.y1 for x in cur), h=float(np.median(hs))))
        cur.clear()

    for ln in usable:
        if not cur:
            cur.append(ln)
            continue
        prev = cur[-1]
        same_page = prev.page == ln.page
        same_col = prev.col == ln.col
        # Baseline pitch / line height. A gap measured from bbox bottom is
        # unreliable: OCR boxes grow to cover descenders (g/y/p) or punctuation,
        # which makes tight English text look like a paragraph break. Pitch
        # between successive baselines is stable across scripts and fonts.
        m = typo.get(ln.page)
        if m is not None:
            pitch_base = m["pitch"]
            h_base = m["h"]
        else:
            # 少行页 / 统计不稳：换算到众数口径，等价于老代码 @1.65
            pitch_base = median_height * 1.65 / 1.35
            h_base = median_height
        pitch_ratio = (ln.y0 - prev.y0) / max(1.0, pitch_base)
        h_ov = _h_overlap_ratio(ln, prev)
        # 同一视觉行（基线几乎相同）上的两块，多半是"标签 + 右对齐取值"，
        # 左右并排但横向不重叠，按断行判据会被拆成两段——这里直接认成一段。
        same_row = abs(ln.y0 - prev.y0) <= max(6.0, median_height * 0.45)
        # 缩进判据改用**相对上一行**的位移：表单类版面的续行停在取值列上，
        # 拿页左边界比会误判成"缩进=新段"（实测备案号被拆成两段）。
        dx = ln.x0 - prev.x0
        tol = max(12.0, h_base * 0.55)
        deep_indent = dx > max(24.0, h_base * 0.9)
        # 行距众数口径下 @1.35 ≈ 老口径 @1.65（pitch≈1.22×行高）；
        # 回退页的 pitch_base 已按老口径放大，故两者共用同一阈值。
        close = pitch_ratio < 1.35
        aligned = h_ov >= 0.55
        geo = same_page and same_col and (close and aligned and not deep_indent)
        re = right_edge.get((prev.page, prev.col))
        ragged = para_rules.ragged_ratio(prev.x1, re) if re else 1.0
        merge = para_rules.should_merge(
            prev, ln, geo, same_row=(same_page and same_row and same_col),
            prev_ragged=ragged, cur_dx=dx, tol=tol, same_page=same_page)
        if merge:
            cur.append(ln)
        else:
            flush()
            cur.append(ln)
    flush()
    return blocks


# ----------------------------------------------------------------------------- word output
def write_docx(blocks: List[Block], out_path: str) -> None:
    """按定稿版式口径生成 .docx（规格见 docx_style.py）。

    口径要点：A4 + 四边 20mm、无页码；正文四号宋体 + 西文 Times New Roman、
    两端对齐、首行缩进 2 字符、段前段后 0、行距固定值 21 磅；标题三级分级；
    表格 Table Grid 无底纹、表内小四居中；插图居中。
    """
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    docx_style.apply_page(doc)
    docx_style.apply_styles(doc)

    for b in blocks:
        if b.kind == "para" and b.text:
            if b.level:
                docx_style.add_heading(doc, b.text, b.level)
            else:
                docx_style.add_body(doc, b.text)
        elif b.kind == "table" and b.rows:
            ncol = max(len(r) for r in b.rows)
            nrow = len(b.rows)
            if ncol == 0 or nrow == 0:
                continue
            tbl = doc.add_table(rows=nrow, cols=ncol)
            for ri, row in enumerate(b.rows):
                for ci in range(ncol):
                    val = row[ci] if ci < len(row) else ""
                    tbl.cell(ri, ci).text = val
            # 快档没有独立的表头元数据，统一按"首行即表头"处理；
            # 高精度档由 build_from_content 按 content.json 的 header 字段决定。
            docx_style.style_table(tbl, header_rows=1)
            gap = doc.add_paragraph()
            docx_style.fmt_para(gap)
        elif b.kind == "figure" and b.img and os.path.isfile(b.img):
            # 复杂图形（流程图/示意图）：截图原样插入对应阅读顺序位置，
            # 宽度按原图占页宽比例缩放，最多占满正文宽度（A4 正文宽 170mm）。
            try:
                from docx.shared import Inches
                w_in = 6.0
                if b.x0 and b.x1 and b.x1 > b.x0:
                    w_in = min(6.0, max(1.5, (b.x1 - b.x0) / 300.0))
                p = doc.add_paragraph()
                docx_style.fmt_para(p, WD_ALIGN_PARAGRAPH.CENTER)
                p.add_run().add_picture(b.img, width=Inches(w_in))
                gap = doc.add_paragraph()
                docx_style.fmt_para(gap)
            except Exception as e:
                print(f"WARN: 插图未能写入 {b.img}: {e}")
    doc.save(out_path)


# ----------------------------------------------------------------------------- output dispatch
def write_output(blocks: List[Block], out_path: str, fmt: str = "docx") -> None:
    """唯一出口：同一份 Block 列表按格式分派，调用方不各写一套。

    docx 是默认交付格式（定稿版式见 docx_style.py）；md 供继续编辑/入库，
    结构与 docx 完全一致（标题层级、块顺序、表格列）。
    """
    if fmt == "md":
        md_out.write_markdown(blocks, out_path)
    else:
        write_docx(blocks, out_path)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    # 行缓冲：web 工作台要实时读进度，管道默认的块缓冲会把日志憋到进程结束
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Local-only PDF -> Word/Markdown (OCR + table restoration)")
    ap.add_argument("pdf", help="input PDF path")
    ap.add_argument("-o", "--output", help="output path (.docx by default, .md with --format md)")
    ap.add_argument("--format", choices=["docx", "md"], default="docx",
                    help="output format: docx (default) or md (GitHub-flavoured Markdown)")
    ap.add_argument("--also-docx", default="",
                    help="with --format md, additionally write a .docx here "
                         "(one OCR pass, two outputs; used by the workbench as the audit carrier)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--fast-ocr", action="store_true",
                    help="use built-in small OCR models instead of PP-OCRv6 medium (faster, less accurate)")
    ap.add_argument("--table-mode", choices=["auto", "full", "none"], default="auto")
    ap.add_argument("--table-pages", default="", help="1-based pages to treat as full tables, e.g. 1,3-5")
    ap.add_argument("--no-borderless", action="store_true",
                    help="disable borderless (no ruling lines) table reconstruction")
    ap.add_argument("--ocr-strategy", default="rapidocr",
                    help="registered OCR strategy name (default rapidocr)")
    ap.add_argument("--table-strategy", default="auto",
                    choices=sorted(TABLE_CHAINS), help="table strategy chain (default auto)")
    ap.add_argument("--audit-json", default="", help="dump per-line OCR底稿 JSON to this path for line-by-line verification")
    ap.add_argument("--xlsx", default="",
                    help="also export detected tables to this .xlsx (one sheet per table; "
                         "long ids kept as text so Excel does not turn them into 4.5E+12)")
    ap.add_argument("--blocks-json", default="",
                    help="dump the final block list here; the workbench uses it to rebuild "
                         "the document after manual text edits")
    ap.add_argument("--retry-low-score", type=float, default=0.90,
                    help="page-level cascade: re-OCR a page at --retry-dpi when more than 15%% of its "
                         "lines score below this (0 disables)")
    ap.add_argument("--retry-dpi", type=int, default=400,
                    help="render dpi for the retry pass (default 400)")
    ap.add_argument("--cache-dir", default="",
                    help="reuse per-page OCR results from this dir (page-level checkpointing)")
    ap.add_argument("--deskew", default="auto",
                    help="skew correction: auto (default, estimate per page) | off | "
                         "an explicit angle in degrees (max 6)")
    ap.add_argument("--orient", default="auto",
                    help="whole-page orientation (90/180/270 sideways/upside-down pages): "
                         "auto (default, detect + rotate upright) | off")
    ap.add_argument("--models-dir", default="",
                    help="PP-OCRv6 medium weights dir; default: PDF2WORD_MODELS_DIR / "
                         "models/PP-OCRv6 / RapidOCR's own PPOCRV6 medium weights")
    ap.add_argument("--no-figures", action="store_true",
                    help="disable complex-figure screenshot insertion (flowcharts/diagrams)")
    ap.add_argument("--figure-min-area", type=float, default=1.0,
                    help="minimum figure area fraction of page (default 1%%)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    pdf = os.path.abspath(args.pdf)
    if not os.path.isfile(pdf):
        print(f"ERROR: not found: {pdf}")
        return 2
    out = args.output or os.path.splitext(pdf)[0] + (".md" if args.format == "md" else ".docx")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # HARD RULE (user, 2026-12-13): ALWAYS OCR, never trust the embedded text
    # layer. PDFs downloaded from the web routinely carry a garbage text layer
    # (uploader's bad OCR, wrong glyph mapping, re-saved by a broken toolchain),
    # so the text layer is treated as untrusted input, not as data. There is
    # deliberately NO opt-in flag: a "trust the text layer" switch that silently
    # produces wrong text is worse than no switch at all.
    force_ocr = True
    ocr = None
    need_ocr = True
    if need_ocr:
        try:
            ocr = build_ocr(medium=not args.fast_ocr, models_dir=args.models_dir)
        except Exception as e:
            print(f"ERROR: local OCR engine unavailable: {e}")
            return 3

    doc = fitz.open(pdf)
    total = len(doc)
    full_pages = _parse_page_range(args.table_pages, total)

    all_lines: List[Line] = []
    all_tables: List[Table] = []
    deco_pages: dict = {}          # page idx -> 装饰层剔除统计
    skews: dict = {}               # page(1-based) -> 实际纠偏角度，0 不入表
    rots: dict = {}                # page(1-based) -> 整页摆正角度（90/180/270），0 不入表
    heights = []
    widths = []
    t0 = time.time()
    tag = _cache_tag(args)
    cache_dir = os.path.abspath(args.cache_dir) if args.cache_dir else ""
    hit = 0
    for idx, page in enumerate(doc):
        ph = page.rect.height
        heights.append(ph)
        widths.append(page.rect.width)
        cached = _load_page_cache(cache_dir, idx, tag) if cache_dir else None
        if cached is not None:
            ls, ts, c_rot, c_skew = cached
            if c_rot:
                rots[idx + 1] = c_rot
            if c_skew:
                skews[idx + 1] = c_skew
            hit += 1
            print(f"[page {idx+1}/{total}] cached ({len(ls)} lines, {len(ts)} tables)", flush=True)
        else:
            ls, ts = process_scan_page(page, idx, ocr, args.table_mode, full_pages,
                                       args.debug, borderless=not args.no_borderless,
                                       render_dpi=args.dpi,
                                       ocr_strategy=args.ocr_strategy,
                                       table_strategy=args.table_strategy,
                                       deskew_mode=args.deskew,
                                       orient_mode=args.orient)
            deco_pages[idx] = getattr(process_scan_page, "last_deco", {}) or {}
            if getattr(process_scan_page, "last_skew", 0.0):
                skews[idx + 1] = process_scan_page.last_skew
            if getattr(process_scan_page, "last_rot", 0):
                rots[idx + 1] = process_scan_page.last_rot
            # 页面级置信度回落：只有"多数行都糊"的页才值得付双倍代价重跑
            if args.retry_low_score > 0 and args.retry_dpi > args.dpi and ls:
                low = [l for l in ls if l.score < args.retry_low_score]
                if len(low) / len(ls) >= 0.15:
                    print(f"[page {idx+1}] low-confidence {len(low)}/{len(ls)} -> retry at "
                          f"{args.retry_dpi}dpi", flush=True)
                    ls2, ts2 = process_scan_page(page, idx, ocr, args.table_mode, full_pages,
                                                 args.debug, borderless=not args.no_borderless,
                                                 render_dpi=args.retry_dpi,
                                                 ocr_strategy=args.ocr_strategy,
                                                 table_strategy=args.table_strategy,
                                                 deskew_mode=args.deskew,
                                                 forced_rot=rots.get(idx + 1, 0))
                    deco_pages[idx] = getattr(process_scan_page, "last_deco", {}) or {}
                    if getattr(process_scan_page, "last_skew", 0.0):
                        skews[idx + 1] = process_scan_page.last_skew
                    ok, why = _retry_verdict(ls, ts, ls2, ts2)
                    if not ok:
                        print(f"[page {idx+1}] retry rejected: {why}", flush=True)
                    else:
                        ls, ts, adopted = _merge_two_passes(ls, ls2, ts, ts2)
                        print(f"[page {idx+1}] retry merged: {len(ls)} lines, "
                              f"{adopted} corrections", flush=True)
            if cache_dir:
                _save_page_cache(cache_dir, idx, tag, ls, ts,
                                 rot=rots.get(idx + 1, 0), skew=skews.get(idx + 1, 0.0))
        all_lines.extend(ls)
        all_tables.extend(ts)
        # 无条件的页级进度行：CLI 与工作台都靠它算进度，必须 flush
        print(f"[page {idx+1}/{total}] ok lines={len(ls)} tables={len(ts)} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)

    page_h_med = float(np.median(heights)) if heights else 842.0
    # 所有坐标现在都在 canonical 300dpi 像素空间（见 CANON_DPI），
    # 页高从 pt 换成同一套像素，跨页判定才不会拿两种单位互相比较。
    scale_ref = CANON_DPI / 72.0
    adj_h = page_h_med * scale_ref

    # ---------------------------------------------------------- 复杂图形截图
    # 流程图 / 示意图：信息在框和连线上，OCR 只会拆出一堆孤立短段。
    # 用 PDF 矢量绘图 + 嵌入图检测图形区，原样截图插入 Word 对应位置。
    all_figures: List[Dict[str, Any]] = []
    fig_dir = os.path.join(os.path.dirname(out), "figures")
    _fig_pages: Dict[int, np.ndarray] = {}
    if not args.no_figures and figure_detect is not None:
        for idx in range(total):
            pw = widths[idx] * scale_ref if idx < len(widths) else adj_h * 0.707
            ph = heights[idx] * scale_ref if idx < len(heights) else adj_h
            page_rot = rots.get(idx + 1, 0)
            tboxes = [[t.x0, t.y0, t.x1, t.y1] for t in all_tables if t.page == idx]
            txt_lines = [{"text": l.text,
                          "box": [l.x0, l.y0, l.x1, l.y1]}
                         for l in all_lines if l.page == idx and not l.drop]
            if page_rot:
                # detect_figures 在本页"原始朝向"的坐标系里工作（矢量/位图坐标直接
                # 来自 PDF），而本页 OCR 行已转到摆正后的坐标系：送进去前逆变换，
                # 拿到的图形框再正变换回来，两边才对得上。
                tboxes = [orient.unmap_box(b, page_rot, pw, ph) for b in tboxes]
                for tl in txt_lines:
                    tl["box"] = orient.unmap_box(tl["box"], page_rot, pw, ph)
            try:
                figs = figure_detect.detect_figures(doc[idx], pw, ph, tboxes,
                                                    text_lines=txt_lines, debug=args.debug)
            except Exception as e:
                if args.debug:
                    print(f"[figure] page {idx+1} detect failed: {e}")
                figs = []
            for fi, fg in enumerate(figs):
                box = fg["box"]
                if page_rot:
                    box = orient.map_box(box, page_rot, pw, ph)
                area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / max(1.0, pw * ph)
                if area_frac < args.figure_min_area / 100.0:
                    continue
                png = os.path.join(fig_dir, f"p{idx+1:03d}_f{fi+1}.png")
                # 摆正过的页（整页转向或纠偏）必须从摆正后的整页图裁，
                # 否则截图是歪的/躺着的，和图内文字对不上
                ang = skews.get(idx + 1, 0.0)
                if ang or page_rot:
                    if idx not in _fig_pages:
                        pim = _render(doc[idx], dpi=CANON_DPI)
                        if page_rot:
                            pim = orient.rotate_quarter(pim, page_rot)
                        if ang:
                            pim = deskew.rotate_keep_size(pim, ang)
                        _fig_pages[idx] = pim
                    ok = _crop_from_img(_fig_pages[idx], box, png)
                else:
                    ok = _crop_figure(doc, idx, box, png)
                if not ok:
                    continue
                # 图内文字已原样在截图里，从正文流剔除，避免"框内字 + 截图"两遍。
                # 标 drop 而非物理删除，base.json 里仍可查（丢字留痕），
                # 且这些文本会出现在 figure 记录的 caption 字段里。
                cap = []
                # 只有矢量流程图才吞图内文字；嵌入图（插图）一律保留其上的正文，
                # 绝不与正文争字——公章上压着日期，删了就是丢真数据。
                if fg.get("source") == "vector":
                    for ln in all_lines:
                        if ln.page != idx or ln.drop:
                            continue
                        cx, cy = (ln.x0 + ln.x1) / 2, (ln.y0 + ln.y1) / 2
                        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                            ln.drop = True
                            cap.append(ln.text)
                all_figures.append({"page": idx + 1, "box": box, "img": png,
                                    "source": fg.get("source", ""),
                                    "shapes": fg.get("shapes", 0),
                                    "caption": "".join(cap)[:120]})
                print(f"[page {idx+1}] figure {fi+1}: {fg.get('source')} "
                      f"box={box} caption={''.join(cap)[:20]!r} "
                      f"-> {os.path.basename(png)}", flush=True)

    _drop_header_footer(all_lines, adj_h, args.debug)

    heights_px = [ln.y1 - ln.y0 for ln in all_lines if not ln.drop]
    med_h = float(np.median(heights_px)) if heights_px else 22.0
    paras = lines_to_paragraphs(all_lines, med_h)

    page_w_med = float(np.median(widths)) * scale_ref if widths else adj_h * 0.707
    blocks: List[Block] = list(paras)
    for t in all_tables:
        # 表格与段落必须同一套坐标系，否则表格永远被排到页尾（原来这里多乘了一次 scale_ref）
        blocks.append(Block(t.y0, "table", rows=t.rows, page=t.page, x0=t.x0, x1=t.x1, y1=t.y1))
    for fg in all_figures:
        # 图形落在文字流之上会造成"框内文字被 OCR 成孤立短段 + 截图"两遍。
        # 这里不删原行（丢字红线），只在同位置放截图；逐页对照里能看到两者关系。
        bx = fg["box"]
        blocks.append(Block(bx[1], "figure", page=fg["page"] - 1,
                            x0=bx[0], x1=bx[2], y1=bx[3], img=fg["img"]))
    # (page, column, heading-first, y) -- headings hoisted to the top of the page,
    # columns read left-to-right so multi-column pages stop interleaving.
    blocks.sort(key=lambda b: (b.page, b.col, 0 if b.elevated else 1, b.y0))

    blocks, merged_tables = _merge_cross_page_tables(blocks, adj_h, page_w_med)
    if merged_tables and args.debug:
        print(f"[tables] merged {merged_tables} cross-page continuation(s)")
    graded = _grade_headings(blocks, med_h)
    if args.debug and graded:
        print(f"[headings] graded {graded} heading block(s)")

    # Dump per-line OCR底稿 for line-by-line verification (per user hard rule).
    if args.audit_json:
        import json
        audit = {
            "pdf": pdf, "dpi": CANON_DPI, "render_dpi": args.dpi,
            "format": args.format,
            "engine": "PP-OCRv6-medium" if not args.fast_ocr else "small",
            "pages": total, "cache_hits": hit,
            "lines": [
                {"page": ln.page + 1, "text": ln.text, "score": round(ln.score, 4),
                 "box": [round(ln.x0, 1), round(ln.y0, 1), round(ln.x1, 1), round(ln.y1, 1)],
                 "dropped": ln.drop, "retried": ln.retried}
                for ln in sorted(all_lines, key=lambda l: (l.page, l.y0, l.x0))
            ],
            "paragraphs": [{"page": b.page + 1, "text": b.text} for b in paras],
            "tables": [{"page": t.page + 1, "rows": t.rows, "source": t.source,
                        "box": [round(t.x0, 1), round(t.y0, 1),
                                round(t.x1, 1), round(t.y1, 1)]}
                       for t in all_tables],
            # 被当作装饰层剔除的东西（斜向水印/浅灰底纹/红章残字），逐页记账，
            # 自检报告里会写明——静默丢字是红线，必须留痕。
            "decorative": {str(k + 1): v for k, v in deco_pages.items() if v},
            # 歪斜纠偏：页码 -> 实际旋转角（度）。工作台逐页对照按同角度摆正预览图，
            # 保证叠加层坐标与 OCR 时看到的像素完全一致。
            "skews": {str(k): v for k, v in sorted(skews.items())},
            # 整页方向：页码 -> 顺时针摆正角度（90/180/270，0 不入表）。
            # 与 skews 叠加生效：先转 rot 再转 skew，预览/叠加层/框选重识别同序合成。
            "rots": {str(k): v for k, v in sorted(rots.items())},
            # 复杂图形截图：页码 / box / 截图路径 / 来源，逐件留痕
            "figures": all_figures,
        }
        ap_path = os.path.abspath(args.audit_json)
        os.makedirs(os.path.dirname(ap_path), exist_ok=True)
        with open(ap_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=2)
        if args.debug:
            print(f"[audit] 底稿 -> {ap_path} ({len(audit['lines'])} lines)")

    write_output(blocks, out, args.format)
    # 表格另存 xlsx：台账/备案表最常见的下一步就是把表格拿去统计，
    # 与其让人从 Word 里再复制一遍（长编号一定被 Excel 吃掉），不如直接给文件。
    if args.xlsx:
        xp = os.path.abspath(args.xlsx)
        ts = [{"rows": t.rows, "page": t.page + 1} for t in all_tables if t.rows]
        if ts:
            xlsx_out.write_xlsx(ts, xp)
            print(f"OK(xlsx) -> {xp} ({len(ts)} sheets)")
        else:
            print("[xlsx] no tables detected, skipped")
    # 成稿块序列落盘：工作台"在线改字"靠它重建成稿，改字不必重跑 OCR
    if args.blocks_json:
        bp = os.path.abspath(args.blocks_json)
        os.makedirs(os.path.dirname(bp) or ".", exist_ok=True)
        payload = [{"kind": b.kind, "text": b.text, "rows": b.rows, "level": b.level,
                    "page": b.page + 1, "img": b.img}
                   for b in blocks if b.kind != "figure" or b.img]
        with open(bp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        if args.debug:
            print(f"[blocks] -> {bp} ({len(payload)})")
    # md 交付时同一遍 OCR 顺手写一份 docx：自检脚本按 docx 结构比对，
    # 再跑一次转换只为审计等于把 OCR 成本翻倍。
    if args.also_docx:
        also = os.path.abspath(args.also_docx)
        if also != out:
            os.makedirs(os.path.dirname(also) or ".", exist_ok=True)
            write_docx(blocks, also)
            print(f"OK(docx) -> {also}")
    print(f"OK -> {out}")
    print(f"format={args.format} pages={total} paragraphs={len(paras)} tables={len(all_tables)} "
          f"figures={len(all_figures)} deskewed={len(skews)} rotated={len(rots)} "
          f"lines_dropped={sum(1 for l in all_lines if l.drop)} "
          f"headings={graded} merged_tables={merged_tables} cache_hits={hit} "
          f"elapsed={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
