# -*- coding: utf-8 -*-
"""版式指纹：一批材料往往是同一套模板，判定结果不该每份重猜。

为什么只记"判定"，不记"结果"
--------------------------
同一批公文（同一台扫描仪、同一套红头模板、同一张附表）在版式上是稳定的：
页面尺寸、版心、正文字号、有没有框线表。这些决定了「表格怎么切」「哪几页整页是表」
「要不要纠偏」。反过来，内容（文字、数字、表格里的行）每份都不同，不能拿来比。

所以指纹只用**与内容无关的版面量**，且全部在 PDF 的 pt 空间里算——不渲染、
不 OCR，一份十几页的材料几百毫秒出结果，上传完就能匹配。

匹配之后怎么用
------------
匹配到同批（相似度 ≥ MATCH_MIN）时，把上一份的**表格判定类参数**（table_mode /
table_pages / borderless / deskew）作为这一份的默认值，并在任务上记明来源。
用户随时可以「改用自动判定」——记忆是为了省事，不是为了替他决定。

一处必须承认的边界：相似只说明"长得像"，不说明"判得对"。所以沿用时要把来源
写在界面上，让人看得见这份是"跟着上一份判的"，判错了知道该改哪。
"""
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

MATCH_MIN = 0.86          # 低于这个相似度不套用：套错了比不套更费事
MAX_PAGES = 40            # 只看前 40 页：够定版式，又不至于在几百页上耗时间

# 只有这几项属于"版式判定"，可以跨文件沿用。
# 落意排除 dpi / fast_ocr / verify / format：那些是每份自己选的性能与产出偏好。
CARRY_KEYS = ("table_mode", "table_pages", "borderless", "deskew")


def _mode(seq: Sequence, default=None):
    seq = [x for x in seq if x is not None]
    if not seq:
        return default
    return Counter(seq).most_common(1)[0][0]


def _scan_profile(pdf_path: str, page_index: int = 0, dpi: int = 100) -> Dict:
    """图像页的版式估计：渲染低 dpi，量墨迹范围、行数、行高。

    为什么非得走图像：本项目的主力是扫描件，PDF 里根本没有文本层——
    只读 text blocks 会得到一份"什么都没有"的指纹，两份同批扫描件相似度 0.5，
    刚好落进"不像"那一档，记忆等于不生效。
    """
    try:
        import cv2
        import numpy as np
        import fitz  # type: ignore
    except Exception:
        return {}
    try:
        with fitz.open(pdf_path) as doc:
            pix = doc[page_index].get_pixmap(dpi=dpi, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif pix.n == 4:
                arr = arr[:, :, :3]
            pt2px = dpi / 72.0
    except Exception:
        return {}
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    try:
        import page_quality
        flat, _bg, _sh = page_quality._flatten(gray)
    except Exception:
        flat = gray
    _th, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = bw > 0
    if mask.mean() < 0.0005:
        return {"source": "scan"}
    h, w = mask.shape[:2]
    cols, rows = mask.sum(0), mask.sum(1)
    cx = (cols > max(2, cols.max() * 0.02)).nonzero()[0]
    ry = (rows > max(2, rows.max() * 0.02)).nonzero()[0]
    if not cx.size or not ry.size:
        return {"source": "scan"}
    body = [round(float(cx[0]) / pt2px, 1), round(float(ry[0]) / pt2px, 1),
            round((w - float(cx[-1])) / pt2px, 1), round((h - float(ry[-1])) / pt2px, 1)]
    # 行：行投影里成段的墨迹带（含表格行，按"带"算）
    rs = cv2.GaussianBlur(rows.reshape(-1, 1).astype(np.float32), (1, 7), 0).ravel()
    hi, lo = float(np.percentile(rs, 98)), float(np.percentile(rs, 20))
    on = rs > lo + 0.35 * max(hi - lo, 1.0)
    runs, cur = [], 0
    for v in on:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    runs = [r for r in runs if 4 <= r <= h * 0.2]
    line_pt = (float(np.median(runs)) / pt2px) if runs else 0.0
    return {"source": "scan", "body_pt": body, "rows_per_page": len(runs),
            "main_font": round(line_pt * 0.72, 1) if line_pt else 0.0}


def fingerprint(pdf_path: str) -> Dict:
    """从 PDF 本身算版式指纹（不渲染、不 OCR）。失败返回 {}。"""
    try:
        import fitz  # type: ignore
    except Exception:
        return {}
    fp: Dict = {}
    try:
        with fitz.open(pdf_path) as doc:
            n = min(doc.page_count, MAX_PAGES)
            if n <= 0:
                return {}
            sizes, rows, ruled_hits, dpi_effs = [], [], [], []
            x0s, y0s, x1s, y1s = [], [], [], []
            fonts: Counter = Counter()
            title_sizes: List[float] = []
            for i in range(n):
                page = doc[i]
                w, h = round(page.rect.width, 1), round(page.rect.height, 1)
                sizes.append((w, h))
                # 文本块：get_text("blocks") 比 "dict" 快一个量级，版心只要包围盒
                blocks = page.get_text("blocks") or []
                texts = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
                rows.append(len(texts))
                if texts:
                    x0s.append(min(float(b[0]) for b in texts))
                    y0s.append(min(float(b[1]) for b in texts))
                    x1s.append(max(float(b[2]) for b in texts))
                    y1s.append(max(float(b[3]) for b in texts))
                # 字号：按字符数加权，别让一个大标题带偏
                try:
                    d = page.get_text("dict")
                    for blk in d.get("blocks") or []:
                        for ln in blk.get("lines") or []:
                            for sp in ln.get("spans") or []:
                                txt = (sp.get("text") or "").strip()
                                if txt:
                                    fonts[round(float(sp.get("size") or 0), 1)] += len(txt)
                                    title_sizes.append(round(float(sp.get("size") or 0), 1))
                except Exception:
                    pass
                # 框线表：贯穿 40% 页宽的水平线，>=3 条就当有表格框线
                try:
                    long_h = 0
                    for dr in page.get_drawings():
                        for it in dr.get("items") or []:
                            if it[0] == "l":
                                p1, p2 = it[1], it[2]
                                if abs(p1.y - p2.y) < 1.2 and abs(p1.x - p2.x) > w * 0.40:
                                    long_h += 1
                                elif abs(p1.x - p2.x) < 1.2 and abs(p1.y - p2.y) > h * 0.40:
                                    long_h += 1
                    ruled_hits.append(long_h)
                except Exception:
                    ruled_hits.append(0)
                try:
                    import page_quality
                    d0, _vec = page_quality._page_dpi(doc, i)
                    if d0:
                        dpi_effs.append(d0)
                except Exception:
                    pass
    except Exception:
        return {}

    if not sizes:
        return {}
    size = _mode(sizes) or sizes[0]
    body = None
    if x0s:
        body = [round(min(x0s), 1), round(min(y0s), 1),
                round(size[0] - max(x1s), 1), round(size[1] - max(y1s), 1)]
    main_font = fonts.most_common(1)[0][0] if fonts else 0.0
    fp = {
        "source": "text",
        "pages": n,
        "size_pt": [round(size[0], 1), round(size[1], 1)],
        "body_pt": body,                       # 左/上/右/下 边距
        "main_font": main_font,
        "max_font": round(max(title_sizes), 1) if title_sizes else 0.0,
        "ruled": (_mode(ruled_hits, 0) or 0) >= 3,
        "rows_per_page": int(_mode(rows, 0) or 0),
        "dpi_eff": round(float(_mode([round(x / 10) * 10 for x in dpi_effs], 0) or 0), 0),
    }
    # 扫描件：PDF 里没有文本层，版心/字号/行数只能从图上量
    if not body or (fp["rows_per_page"] or 0) < 2:
        scan = _scan_profile(pdf_path)
        if scan:
            fp["source"] = "scan"
            if scan.get("body_pt"):
                fp["body_pt"] = scan["body_pt"]
            if scan.get("rows_per_page"):
                fp["rows_per_page"] = int(scan["rows_per_page"])
            if scan.get("main_font") and not fp["main_font"]:
                fp["main_font"] = scan["main_font"]
    return fp


def _rel(a: float, b: float, tol: float) -> float:
    """差值打分：完全相同 1，超出 tol 为 0。"""
    if a is None or b is None:
        return 0.5
    return max(0.0, 1.0 - abs(float(a) - float(b)) / max(tol, 1e-6))


def similarity(a: Dict, b: Dict) -> float:
    """两份文件的版式相似度 0..1。只比版面量，不比内容。"""
    if not a or not b:
        return 0.0
    parts, weights = [], []
    sa, sb = a.get("size_pt") or [0, 0], b.get("size_pt") or [0, 0]
    # 页面尺寸：差 4pt（约 1.4mm）以内算同一套纸
    parts.append(_rel(sa[0], sb[0], 4.0) * 0.5 + _rel(sa[1], sb[1], 4.0) * 0.5)
    weights.append(0.20)

    ba, bb = a.get("body_pt"), b.get("body_pt")
    if ba and bb:
        # 版心四条边各差 8pt（2.8mm）以内算同一模板；取平均
        parts.append(sum(_rel(x, y, 8.0) for x, y in zip(ba, bb)) / 4.0)
        weights.append(0.40)
    else:
        parts.append(0.5)
        weights.append(0.20)

    parts.append(_rel(a.get("main_font"), b.get("main_font"), 1.5))
    weights.append(0.20)

    parts.append(1.0 if bool(a.get("ruled")) == bool(b.get("ruled")) else 0.0)
    weights.append(0.12)

    parts.append(_rel(a.get("rows_per_page") or 0, b.get("rows_per_page") or 0, 12))
    weights.append(0.08)

    tw = sum(weights)
    return round(sum(p * w for p, w in zip(parts, weights)) / tw, 3) if tw else 0.0


def _mm(pt: float) -> float:
    return pt * 25.4 / 72.0


def describe(fp: Dict) -> str:
    """人话描述：A4 210×297mm · 版心 156×225mm · 正文 12pt · 有框线表。"""
    if not fp:
        return "版式未知"
    w, h = (fp.get("size_pt") or [0, 0])
    bits = []
    nm = _paper_name(w, h)
    bits.append(nm or ("%.0f×%.0fmm" % (_mm(w), _mm(h))))
    b = fp.get("body_pt")
    scan = fp.get("source") == "scan"
    if b:
        bw = _mm(w - b[0] - b[2])
        bh = _mm(h - b[1] - b[3])
        if 20 < bw < w * 0.98 and 20 < bh < h * 0.98:
            # 扫描件量的是墨迹范围（含页码/表格线），说"版心"会让人以为能拿去排版
            bits.append(("%s %.0f×%.0fmm" % ("墨迹范围" if scan else "版心", bw, bh)))
    if fp.get("main_font"):
        bits.append(("字高约 %gpt" if scan else "正文 %gpt") % fp["main_font"])
    if not scan:
        # 图像页没有矢量线条，"无框线表"只是没测到，不是真没有
        bits.append("有框线表" if fp.get("ruled") else "无框线表")
    if fp.get("rows_per_page"):
        bits.append("每页约 %d 行" % fp["rows_per_page"])
    if fp.get("dpi_eff"):
        bits.append("底图 %.0fdpi" % fp["dpi_eff"])
    return " · ".join(bits)


def _paper_name(w: float, h: float) -> str:
    """只认最常见的几种纸张，认不出就报尺寸。"""
    for name, (pw, ph) in (("A4", (595.0, 842.0)), ("A4 横", (842.0, 595.0)),
                           ("A3", (842.0, 1191.0)), ("B5", (499.0, 709.0)),
                           ("Letter", (612.0, 792.0))):
        if abs(w - pw) < 6 and abs(h - ph) < 6:
            return name
    return ""


DEFAULTS = {"table_mode": "auto", "table_pages": "", "borderless": True, "deskew": "auto"}


def carry_opts(fp: Dict, opts: Dict) -> Dict:
    """从上一份的 opts 里挑出可沿用的判定项——只挑**与默认不同**的。

    全默认的 opts 抄过去什么也没改变；把它列进"表格判定按那份来"，
    用户会以为记忆在起作用，其实是个空动作。宁可什么都不说。
    """
    out = {}
    for k in CARRY_KEYS:
        if not opts or k not in opts:
            continue
        v = opts.get(k)
        if v is None or v == DEFAULTS.get(k):
            continue
        if isinstance(v, str) and not v.strip():
            continue
        if k == "borderless" and v is True:
            continue
        out[k] = v
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="版式指纹")
    ap.add_argument("pdf", nargs="+")
    a = ap.parse_args()
    fps = [fingerprint(p) for p in a.pdf]
    for p, fp in zip(a.pdf, fps):
        print(p, "->", describe(fp))
        print("   ", json.dumps(fp, ensure_ascii=False))
    if len(fps) > 1:
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                print("sim %s ~ %s = %s" % (os.path.basename(a.pdf[i]),
                                            os.path.basename(a.pdf[j]),
                                            similarity(fps[i], fps[j])))
