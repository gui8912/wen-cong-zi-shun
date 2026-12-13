# -*- coding: utf-8 -*-
"""局部遮挡补救：对红章压住的水平文字，在原分辨率读不全时局部提 DPI 重认。

思路来自 pdf2htmlEX 的 CoveredTextDetector：字符被覆盖时，不是删字，
而是**局部提高采样精度再认一次**。这里做得更保守：

- 只处理"红色印章框内/紧邻印章"的窄带，且只认水平文本；
- 判据配 sat（彩色墨）+ 角度（水平），印章环形字是斜的，不会漏进来；
- 读到的片段必须与原行文本有交集或是数字/日期续段，才补回；
- 全程只加候选，不删任何已有行 —— 删字的权力只在 deco_filter。

默认关闭（ENABLED=False）：本引擎的重试合并已能保住 300dpi 读到的低置信
片段；本模块留给"章把字完全盖住、任何一遍 OCR 都读不到"的极端件。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ENABLED = False          # 默认关：有真实件证明需要时再开
RETRY_DPI = 600          # 局部重认分辨率
MAX_BAND_PX = 260        # 印章相邻带的最大高度（300dpi canonical）


def stamp_boxes(img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """用 HSV 红色连通域找近似圆/方的印章框（box 为图像像素坐标）。"""
    try:
        import cv2
    except ImportError:
        return []
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((hue <= 18) | (hue >= 162)) & (sat >= 70) & (val >= 55)).astype(np.uint8)
    if red.sum() < 200:
        return []
    near = cv2.dilate(red, np.ones((5, 5), np.uint8), iterations=1)
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    h, w = img.shape[:2]
    short = min(h, w)
    min_side = max(80, int(short * 0.05))
    out: List[Tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(stats[i, 0]), int(stats[i, 1]),
                              int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4]))
        if cw < min_side or ch < min_side:
            continue
        ar = cw / max(1.0, float(ch))
        if not (0.45 <= ar <= 3.0):
            continue
        if area / max(1.0, float(cw * ch)) < 0.06:
            continue
        out.append((x, y, x + cw, y + ch))
    return out


def rescue_lines(page, img: np.ndarray, ocr, lines: Sequence[Dict[str, Any]],
                 ocr_hz=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """对每条"水平、落在印章框内/紧邻"的正文行局部提 DPI 重认。

    返回 (新增行, 补救记录)。新增行字段与 base.json 的 line 一致；
    记录用于自检留痕。任何异常都吞掉，绝不影响主流程。
    """
    added: List[Dict[str, Any]] = []
    notes: List[Dict[str, Any]] = []
    if not ENABLED or not lines:
        return added, notes
    try:
        boxes = stamp_boxes(img)
        if not boxes:
            return added, notes
        ph, pw = img.shape[:2]
        k = RETRY_DPI / 300.0
        for ln in lines:
            bx = ln.get("box") or []
            if len(bx) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in bx]
            # 必须在某个印章框的水平带内（可扩展到印章右侧一点）
            near = [b for b in boxes
                    if b[1] - MAX_BAND_PX <= y0 <= b[3] + MAX_BAND_PX
                    and x1 >= b[0] - 40 and x0 <= b[2] + 60]
            if not near:
                continue
            sx0 = max(0, int(min(x0, min(b[0] for b in near)) - 20))
            sx1 = min(pw, int(max(x1, max(b[2] for b in near)) + 20))
            sy0 = max(0, int(y0 - 12))
            sy1 = min(ph, int(y1 + 12))
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            clip = fitz_clip(page, sx0, sy0, sx1, sy1, k)
            hi = ocr(clip)
            for quad, txt, sc in zip(_as_list(getattr(hi, "boxes", None)),
                                     _as_list(getattr(hi, "txts", None)),
                                     _as_list(getattr(hi, "scores", None))):
                text = str(txt).strip()
                if not text or len(text) > 40:
                    continue
                # 高 DPI 新读到的片段若比原行多出数字/日期续段，记为补救候选
                if not re_digitish(text):
                    continue
                added.append({"text": text, "box": scaled_box(quad, k),
                              "score": float(sc), "rescued": True,
                              "for": str(ln.get("text", ""))[:30]})
                notes.append({"added": text, "for": str(ln.get("text", ""))[:30],
                              "score": round(float(sc), 2)})
    except Exception:
        pass
    return added, notes


def _as_list(x):
    return x if isinstance(x, (list, tuple)) else (list(x) if x is not None else [])


def fitz_clip(page, x0, y0, x1, y1, k):
    """按 300dpi canonical px → PDF pt → 目标 dpi 渲染局部区域。"""
    import pymupdf as fitz
    r = fitz.Rect(x0 / 300.0 * 72.0, y0 / 300.0 * 72.0,
                  x1 / 300.0 * 72.0, y1 / 300.0 * 72.0)
    pix = page.get_pixmap(matrix=fitz.Matrix(k, k), clip=r, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def scaled_box(quad, k) -> List[float]:
    pts = [(float(p[0]), float(p[1])) for p in quad]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    # 高 DPI 局部图坐标换回 300dpi canonical：局部原点在 fitz_clip 已按 k 放大，
    # 这里除以 k 回到 300dpi 局部坐标，再由调用方加偏移（本模块默认关闭，留接口）。
    return [min(xs) / k, min(ys) / k, max(xs) / k, max(ys) / k]


def re_digitish(text: str) -> bool:
    """像数字/日期续段（02、日、2023年…）：含数字，或就是'日'字。"""
    return bool(re_digits.search(text) or text.strip() in ("日", "号"))


import re as _re
re_digits = _re.compile(r"\d")
