# -*- coding: utf-8 -*-
"""能力边界：这块现在这套流程认不了，就明说——别给一份像样的错稿。

和 page_quality 是两件事
----------------------
page_quality 回答「原件行不行」（糊、歪、淡 → 重扫）。
这里回答「我认得了吗」（图里的字、竖排、算式 → 换办法）。
处置完全不同，混在一起最坏的结果是：页质显示"正常"，人就把稿子当核对过了送出去，
而实际上某页图里的那张附表整块没进正文。

三条不做的猜想（宁可不说，不说错）
-----------------------------
① 手写：笔画宽度、连笔、倾斜在灰度图上没有可靠判据，行书和印刷体的统计量重叠。
② 扫描件上的公式**图**：分式/根号的版式识别要专门模型（要 GPU）。这里只看
   **已经识别出来的文本像不像算式**——看的是结果，不是它的样子。
③ 印章压字、图章里的字：同上，不猜。

三类判断（每条都给得出可核对的数）
----------------------------
imgtext   图里的字：矢量页上有成块图片，那块区域文本层没字 → 转换后这块是空的
vertical  竖排：文本层看字的方向；图像页看行/列投影哪个方向才有"字行空隙"结构
formula   算式：已有识别结果里出现算式行（分式、上下标会被压成一行）

为什么竖排要"反过来看"
------------------
横排页的行投影有"行带 + 行距"的双峰结构（低谷占比高），列投影因为字挨着字，
低谷很少；竖排页正好掉过来。所以判据不是"看有没有竖线"，而是比两个方向的
低谷占比谁更大——这条对古籍、竖排公文、竖排表格都成立，且能拿数值复核。
"""
import os
import re
from typing import Dict, List, Optional, Sequence

# 图片占页面积：太小是印章/图标（本来就没字），太大是整页扫描（本来就该 OCR）
IMG_MIN_AREA = 0.12
IMG_MAX_AREA = 0.85
# 那块图里文本层少于这么多字，就当"图里的字没进来"而不是"图上有少量标注"
IMG_MIN_CHARS = 8

VERT_TEXT_MIN = 0.15       # 文本层里竖排字符占比
VERT_GAP_DIFF = 0.12       # 列低谷占比 - 行低谷占比 超过这个才判竖排
VERT_MIN_SIDE = 4          # 竖排至少这么多列
VERT_LINE_N = 3            # 有这么多条长横线就按表格页看，不判竖排

# 算式：必须有"关系"（等号/除号/分数/比较/根号），且几乎没中文。
# 只有乘号、横杠、百分号的不算——尺寸、日期、区间都长这样（见 looks_like_formula）
_STRONG_OPS = "=÷/≤≥≈√∫∑"
_MATH_OPS = set("=+-−×÷±√≤≥≈≠≡∑∏∫∂∞%‰^")
FORMULA_MIN_RATIO = 0.45
FORMULA_MAX_CJK = 2

KIND_NAME = {"imgtext": "图里的字", "vertical": "竖排", "formula": "算式"}
KIND_ADVICE = {
    "imgtext": "图里那块没进正文，给的电子版原文能补上；补不了就人工敲进去",
    "vertical": "竖排行文按横排认会串成一团，这类页别用这份稿子送审",
    "formula": "分式、上下标会被压成一行，核对时逐条对着原件看",
}


# --------------------------------------------------------------------------- #
# 图像侧
# --------------------------------------------------------------------------- #
def _ink_gaps(mask) -> Dict:
    """墨迹区内，行/列两个方向的"空线"占比——字行之间的空隙落在哪个方向。

    返回 {row_gap, col_gap, rows, cols, ink}：
    row_gap 大 = 每行之间有空白 = 横排；col_gap 大 = 每列之间有空白 = 竖排。
    """
    import numpy as np
    h, w = mask.shape[:2]
    out = {"row_gap": 0.0, "col_gap": 0.0, "rows": 0, "cols": 0,
           "ink": float(mask.mean())}
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return out
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    sub = mask[y0:y1, x0:x1]
    if sub.size == 0:
        return out
    rows = sub.sum(1)
    cols = sub.sum(0)
    out["rows"], out["cols"] = sub.shape

    def _gap(prof, span):
        # 空线阈值按"该方向满墨"的 3% 取：一像素描边、字距 1~2px 都不算空隙
        thr = max(1.0, float(prof.max()) * 0.03)
        return float((prof < thr).mean()), int((prof >= thr).sum())

    rg, rn = _gap(rows, sub.shape[0])
    cg, cn = _gap(cols, sub.shape[1])
    out["row_gap"], out["col_gap"] = round(rg, 3), round(cg, 3)
    out["row_band"] = rn
    out["col_band"] = cn
    return out


def _long_hlines(gray) -> int:
    """图上贯穿 40% 页宽的水平线有几条——表格页专用，用来把表排除在竖排之外。"""
    try:
        import cv2
        import numpy as np
    except Exception:
        return 0
    try:
        h, w = gray.shape[:2]
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 12)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(w * 0.12)), 1))
        hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(hor, 8)
        return int(sum(1 for i in range(1, n)
                       if stats[i, cv2.CC_STAT_WIDTH] > w * 0.40
                       and stats[i, cv2.CC_STAT_HEIGHT] <= max(3, h * 0.01)))
    except Exception:
        return 0


def _vertical_from_image(page, dpi: float = 110) -> Optional[Dict]:
    """图像页判竖排：渲染一档低 dpi，比两个方向的空隙结构。"""
    try:
        import cv2
        import fitz
        import numpy as np
    except Exception:
        return None
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    except Exception:
        return None
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif pix.n == 4:
        arr = arr[:, :, :3]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    try:
        import page_quality
        flat, _bg, _sh = page_quality._flatten(gray)   # 不平场，右侧暗页会被当成满墨
    except Exception:
        flat = gray
    _th, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = bw > 0
    if mask.mean() < 0.004 or mask.mean() > 0.60:
        return None                      # 近乎空白或整页发黑，量不出行文方向
    if _long_hlines(gray) >= VERT_LINE_N:
        return {"skip": "table"}          # 表格页的列间空白不说明竖排
    g = _ink_gaps(mask)
    diff = g["col_gap"] - g["row_gap"]
    if diff < VERT_GAP_DIFF or g["col_band"] < VERT_MIN_SIDE:
        return {"vertical": False, **g, "diff": round(diff, 3)}
    return {"vertical": True, **g, "diff": round(diff, 3)}


def _vertical_from_text(page) -> Optional[Dict]:
    """文本层判竖排：看 span 的方向向量。竖排的 |dir.x| 接近 0。"""
    try:
        d = page.get_text("dict")
    except Exception:
        return None
    vert = total = 0
    for blk in d.get("blocks") or []:
        for ln in blk.get("lines") or []:
            dx = 1.0
            dr = ln.get("dir")
            if isinstance(dr, (list, tuple)) and len(dr) >= 2:
                dx = abs(float(dr[0]))
            for sp in ln.get("spans") or []:
                t = (sp.get("text") or "").strip()
                if not t:
                    continue
                total += len(t)
                if dx < 0.30:
                    vert += len(t)
    if total < 20:
        return None
    return {"vertical": vert / float(total) >= VERT_TEXT_MIN,
            "vert_ratio": round(vert / float(total), 3), "chars": total}


def _imgtext_blocks(page) -> List[Dict]:
    """矢量页上"有图、图里的区域文本层没字"的块。

    整页扫描不算：那是本流程要 OCR 的对象，不是漏掉的一块。
    """
    out: List[Dict] = []
    rect = page.rect
    parea = float(rect.width) * float(rect.height)
    if parea <= 1:
        return out
    try:
        infos = page.get_image_info() or []
    except Exception:
        return out
    if not infos:
        return out
    try:
        words = page.get_text("blocks") or []
    except Exception:
        words = []
    if not words:
        return out                       # 整页没文本层：属于扫描件，走 OCR
    for it in infos:
        try:
            bb = it.get("bbox") or (0, 0, 0, 0)
            x0, y0, x1, y1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
            area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            ratio = area / parea
            if ratio < IMG_MIN_AREA or ratio > IMG_MAX_AREA:
                continue
            inside = 0
            for b in words:
                bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    inside += len(str(b[4]).strip())
            if inside < IMG_MIN_CHARS:
                out.append({"area": round(ratio, 3),
                            "pt": [round(x1 - x0, 1), round(y1 - y0, 1)],
                            "chars": inside})
        except Exception:
            continue
    return out


# --------------------------------------------------------------------------- #
# 文本侧：算式
# --------------------------------------------------------------------------- #
def looks_like_formula(text: str) -> bool:
    """这一行是不是"算式"：有关系的算式（= ÷ / ≤ ≥ ≈ √ ∫ ∑），且几乎没中文。

    只有乘号/横杠/百分号的一律不报："规格：120×80×60mm"、"2026-12-15"、
    "5%-10%" 都长这样，把它们当"公式"会让提示整天响，响久了就没人看。
    代价是"2+3×4"这种纯算式不报——公文里它几乎总是尺寸，不是算式。
    """
    s = (text or "").strip()
    if len(s) < 4:
        return False
    ops = sum(1 for ch in s if ch in _MATH_OPS)
    if ops < 1:
        return False
    digits = sum(1 for ch in s if ch.isdigit() or ch in ".．")
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    if cjk > FORMULA_MAX_CJK:
        return False
    if (ops + digits) < len(s) * FORMULA_MIN_RATIO:
        return False
    return any(ch in s for ch in _STRONG_OPS)


def _formula_rows(paragraphs: Sequence[Dict]) -> Dict[int, List[str]]:
    """按页收算式行（最多每页留两行示例，够人认出来就行）。"""
    hit: Dict[int, List[str]] = {}
    for b in paragraphs or []:
        txt = str(b.get("text") or "")
        try:
            pg = int(b.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if pg <= 0:
            continue
        # 表格行拼起来再看：单元格里的数字算式常被切成好几个格子
        if b.get("rows"):
            txt = " ".join(" ".join(str(c) for c in r) for r in (b.get("rows") or []))
        for line in re.split(r"[\n\r]+", txt):
            if looks_like_formula(line):
                lst = hit.setdefault(pg, [])
                if len(lst) < 2:
                    lst.append(line.strip()[:28])
    return hit


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def analyze(pdf_path: str, paragraphs: Optional[Sequence[Dict]] = None,
            pages: Optional[Sequence[int]] = None, dpi: float = 110,
            rots: Optional[Dict[str, int]] = None) -> Dict:
    """逐页看这块认不认得了。

    打不开原 PDF 一律返回 {}，不返回"没发现问题"——"查不了"和"查过没问题"
    是两件事，把前者写成后者，等于给了张空白的通行证。

    注意 `fitz.open(None)` 不抛错，它开出一个 0 页的空文档——所以路径空/不存在
    必须在开文档之前挡掉，否则"原件不在"会一路走到 `pages: []`，
    长得和"查过没发现"一模一样。

    rots：主流程对该页做过的整页摆正角（base.json 的 rots）。转过 90/180/270 的页
    方向问题已经处理过，不能再按原页的空隙结构判成"竖排行文"——那会误导成重扫也没用。
    """
    if not pdf_path or not os.path.isfile(str(pdf_path)):
        return {}
    try:
        import fitz  # type: ignore
    except Exception:
        return {}
    rows: List[Dict] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return {}
    try:
        total = doc.page_count
        if total <= 0:
            return {}          # 0 页不是"没问题"，是没得查
        f_rows = _formula_rows(paragraphs or [])
        want = {int(p) for p in (pages or []) if 1 <= int(p) <= total}
        if not pages:
            want = set(range(1, total + 1))
        # 算式行可能落在没被要求看的页上：既然已经识别出这些文本，顺手一起报
        want |= {p for p in f_rows if 1 <= p <= total}
        # 真要看的页数：total 记的是"有问题的页数"，0 页受检和"查了 30 页都没事"
        # 在数字上一模一样。分开放，调用方才有办法分辨。
        checked = len(want)
        for pno in sorted(want):
            page = doc[pno - 1]
            kinds: List[str] = []
            notes: List[str] = []
            why: Dict = {}
            for blk in _imgtext_blocks(page):
                kinds.append("imgtext")
                notes.append("有 %.0f×%.0fpt 的图（占页 %.0f%%），那块文本层只有 %d 个字"
                             % (blk["pt"][0], blk["pt"][1], blk["area"] * 100, blk["chars"]))
                why["imgtext"] = blk
                break
            try:
                rot = int((rots or {}).get(str(pno)) or 0) % 360
            except (TypeError, ValueError):
                rot = 0
            if rot not in (90, 180, 270):
                vt = _vertical_from_text(page)
                if vt is None:
                    vs = _vertical_from_image(page, dpi=dpi)
                    if vs and vs.get("vertical"):
                        kinds.append("vertical")
                        notes.append("图像页的列间空隙 %.0f%% 而行间只有 %.0f%%，是竖排行文"
                                     % (vs["col_gap"] * 100, vs["row_gap"] * 100))
                        why["vertical"] = vs
                elif vt.get("vertical"):
                    kinds.append("vertical")
                    notes.append("文本层有 %.0f%% 的字是竖排方向" % (vt["vert_ratio"] * 100))
                    why["vertical"] = vt
            if f_rows.get(pno):
                kinds.append("formula")
                ex = f_rows[pno]
                notes.append("%d 行像算式：%s" % (len(ex), "；".join(ex)))
                why["formula"] = {"rows": len(ex), "sample": ex}
            if kinds:
                rows.append({"page": pno, "kinds": kinds, "notes": notes, "why": why})
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return {"pages": rows, "summary": summarize(rows, checked=checked)}


def summarize(rows: Sequence[Dict], checked: Optional[int] = None) -> Dict:
    """整篇一句：几页里有现在认不了的内容，分别是什么。

    checked 是实际受检页数（缺省按"每页都有问题"退算，只为老调用方便）；
    它和 total 分开：total=0 + checked=30 才是"这 30 页查过、没认不了的"。
    """
    pages = [int(r.get("page") or 0) for r in rows if r.get("page")]
    cnt: Dict[str, int] = {}
    for r in rows:
        for k in r.get("kinds") or []:
            cnt[k] = cnt.get(k, 0) + 1
    if checked is None:
        checked = len(pages)
    if not pages:
        return {"total": 0, "pages": [], "kinds": cnt, "checked": checked,
                "advice": "查了 %d 页，没发现这套流程认不了的内容" % checked
                if checked else "没检查任何页（原件可能不在）"}
    ps = "、".join(str(p) for p in pages[:8]) + ("…" if len(pages) > 8 else "")
    bits = []
    for k in ("vertical", "imgtext", "formula"):
        if cnt.get(k):
            bits.append("%s %d 页" % (KIND_NAME[k], cnt[k]))
    advice = "第 %s 页有现在认不了的内容（%s）：这几处别直接信，也要人工补" % (ps, "，".join(bits))
    return {"total": len(pages), "pages": pages, "kinds": cnt, "checked": checked,
            "advice": advice}


def load_paragraphs(job_dir: str) -> List[Dict]:
    """从任务的 blocks.json 取段落（含表格行），供算式判断用。"""
    import json
    for name in ("blocks.json", "base.json"):
        p = os.path.join(job_dir, name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if isinstance(data, dict):
            data = data.get("blocks") or data.get("paragraphs") or []
        if isinstance(data, list) and data:
            return [b for b in data if isinstance(b, dict)]
    return []


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="能力边界检查")
    ap.add_argument("pdf", nargs="+")
    a = ap.parse_args()
    for p in a.pdf:
        paras = load_paragraphs(os.path.dirname(os.path.abspath(p)))
        r = analyze(p, paragraphs=paras)
        print(p, "->", r["summary"]["advice"])
        for row in r["pages"]:
            print("   第 %d 页 %s：%s" % (row["page"], "/".join(row["kinds"]), "；".join(row["notes"])))
