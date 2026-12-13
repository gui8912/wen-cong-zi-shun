# -*- coding: utf-8 -*-
"""有框表格：以**印刷框线**为准重建行列，再把 OCR 行按几何塞进格子。

为什么有这个东西：SLANetPlus 这类表格模型是靠"文字基线"猜行边界的，
碰到"一个格子竖直方向写了四五行、隔壁格子只有一行"的表（药监备案表里
「医疗器械经营备案范围」就是典型），它的行边界会切在文字基线上：

    · 格子里**第一行**文字被切到上一格之外 → 直接丢字
    · 格子里**最后一行**文字被切到下一格 → 跑到「医疗器械经营许可证编号」里

实测那份件丢的正是 "6801基础外科手术器械;6803神经外科手术器械;6807胸腔心"。

而这张纸上本来就有印刷框线。框线是排版事实，比模型猜的行边界可靠。
所以：先投影出横线/竖线 → 得到真实行列 → 每条 OCR 行按中心点落格。
竖线在某一行没画（合并单元格）就在那一行合并——这正是表单要的效果。

检不出框线（或检出的格子明显不合理）时返回 None，调用方继续用模型结果。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MIN_ROWS = 2
MIN_COLS = 2
ASSIGN_MIN = 0.90        # 至少这么多行要落进格子
EMPTY_ROW_MAX = 0.35     # 空行占比上限（超过说明框线没检全）
RULE_TOL_PX = 7.0        # 两条线挨得这么近就并成一条（双线边框）


def _runs(arr: np.ndarray, thresh: float) -> List[Tuple[int, int]]:
    on = arr >= thresh
    out: List[Tuple[int, int]] = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(on) - 1))
    return out


def _cluster(centers: Sequence[float], tol: float = RULE_TOL_PX) -> List[float]:
    if not centers:
        return []
    out = [float(centers[0])]
    for c in centers[1:]:
        if c - out[-1] <= tol:
            out[-1] = (out[-1] + c) / 2.0
        else:
            out.append(float(c))
    return out


def detect_rules(crop: np.ndarray) -> Tuple[List[float], List[float], Any, Any]:
    """返回 (横线中心 ys, 竖线中心 xs, bw, vert) —— 后两个给落格时的覆盖率检查用。"""
    try:
        import cv2
    except ImportError:
        return [], [], None, None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    kw = max(30, int(w * 0.55))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    kh = max(20, int(h * 0.04))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh)))
    hp = (horiz > 0).sum(axis=1)
    vp = (vert > 0).sum(axis=0)
    ys = _cluster([(a + b) / 2.0 for a, b in _runs(hp, w * 0.55)])
    xs = _cluster([(a + b) / 2.0 for a, b in _runs(vp, h * 0.05)])
    return ys, xs, bw, vert


def _rule_present(vert, band: Tuple[float, float], x: float) -> bool:
    if vert is None:
        return True
    h = vert.shape[0]
    y0 = max(0, int(band[0]) + 1); y1 = min(h, int(band[1]) - 1)
    if y1 - y0 < 8:
        return False
    xi = int(round(x))
    seg = vert[y0:y1, max(0, xi - 2):xi + 3]
    return seg.size > 0 and float((seg > 0).any(axis=1).mean()) >= 0.45


def _join(parts: Sequence[str]) -> str:
    """单元格里多行文字接起来。

    行边界只要有**一侧是中文**就不加空格：中文换行断在字中间（"设|备"要接成
    "设备"），"6810|矫形" 也不能变成 "6810 矫形"。两侧都不是中文（";" 与
    "6857"、纯英文断词）才补一个空格——那里原本就是空格或换行。
    """
    def cjk(ch: str) -> bool:
        return "\u4e00" <= ch <= "\u9fff" or ch in "，。、；：（）【】《》“”‘’！？·"

    out = ""
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        if not out:
            out = p
            continue
        glue = "" if (cjk(out[-1]) or cjk(p[0])) else " "
        out += glue + p
    return out


def reconstruct(crop: np.ndarray, items: Sequence[Dict[str, Any]],
                debug: bool = False) -> Optional[Dict[str, Any]]:
    """用印刷框线重建表格。成功返回 {rows, n_rows, n_cols, ys, xs, assigned}。"""
    ys, xs, _bw, vert = detect_rules(crop)
    if len(ys) < MIN_ROWS or len(xs) < MIN_COLS:
        return None
    rows = _fill(ys, xs, vert, items)
    # 某一列在所有行里都是空的 -> 大概率是误检的竖线，去掉再来一遍
    n_cols = len(xs) - 1
    if n_cols >= 3:
        used = [False] * n_cols
        for r in rows["rows"]:
            for i, c in enumerate(r):
                if c:
                    used[i] = True
        if not all(used):
            keep = [xs[0]] + [xs[i + 1] for i in range(n_cols) if used[i]] + [xs[-1]]
            if len(keep) >= MIN_COLS + 1:
                xs = keep
                rows = _fill(ys, xs, vert, items)
    info = rows
    if info["assigned"] < ASSIGN_MIN * max(1, len(items)):
        if debug:
            print(f"[grid] rejected: assigned {info['assigned']}/{len(items)}")
        return None
    empties = sum(1 for r in info["rows"] if not any(r))
    if empties > EMPTY_ROW_MAX * len(info["rows"]):
        if debug:
            print(f"[grid] rejected: {empties}/{len(info['rows'])} empty rows")
        return None
    info.update({"n_rows": len(info["rows"]), "n_cols": len(xs) - 1})
    return info


EXPAND_MAX = 0.20       # 列框最多随内容扩张 20%（防吞相邻列）


def _fill(ys: List[float], xs: List[float], vert, items) -> Dict[str, Any]:
    """把 OCR 行落进框线围出的格子；落格只认几何，不认文字。

    比最初版多两处（借鉴 table-transformer 的列框扩张/未归列兜底）：

    1. **多级表头 / 合并单元格归最左父列**：若一条 OCR 行的 x 跨度压在两条
       竖线之上（跨了多个 active 区间），按"累计宽度"把它归到覆盖起点那一列
       （最左父列），不再按中心点塞进中间列——否则表头层级会错位。
    2. **未归列词二次兜底**：第一遍落在所有边界之外的词不直接丢，先收进
       unknown；等列框按已落格内容扩张（最多 20% 列宽）后再判一次重叠归列。
       判不回来的才丢，并记账，便于 debug 看落格率。
    """
    import bisect
    n_r = len(ys) - 1
    n_c = len(xs) - 1
    line_h = 1.0
    if items:
        hs = sorted(it["box"][3] - it["box"][1] for it in items)
        line_h = max(1.0, hs[len(hs) // 2])
    tol_y = line_h * 1.6
    tol_x = line_h * 1.6

    cells: List[List[List[Tuple[float, float, str]]]] = [
        [[] for _ in range(n_c)] for _ in range(n_r)]
    unknown: List[Tuple[Dict[str, Any], int]] = []
    assigned = 0
    col_ext: List[Optional[List[float]]] = [None] * n_c  # [min_x0, max_x1] 随内容扩张

    for it in items:
        x0, y0, x1, y1 = it["box"]
        cy = (y0 + y1) / 2.0
        cx = (x0 + x1) / 2.0
        ri = bisect.bisect_right(ys, cy) - 1
        if ri < 0:
            if cy >= ys[0] - tol_y:
                ri = 0
            else:
                continue
        elif ri >= n_r:
            if cy <= ys[-1] + tol_y:
                ri = n_r - 1
            else:
                continue
        band = (ys[ri], ys[ri + 1])
        active = [xs[0]] + [x for x in xs[1:-1] if _rule_present(vert, band, x)] + [xs[-1]]

        # 越界判定：整段都在最左/最右边界之外 -> 先收进 unknown 二次兜底
        if cx < active[0] - tol_x or cx > active[-1] + tol_x:
            unknown.append((it, ri))
            continue

        li = max(0, min(len(active) - 2, bisect.bisect_right(active, x0 + 1.0) - 1))
        rj = max(0, min(len(active) - 2, bisect.bisect_right(active, x1 - 1.0) - 1))
        if rj > li:
            # 跨多个 active 区间：合并单元格 / 多级表头 -> 归最左父列
            ai = li
        else:
            ai = max(0, min(len(active) - 2, bisect.bisect_right(active, cx) - 1))

        gi = bisect.bisect_left(xs, active[ai] - 1.0)
        gi = max(0, min(n_c - 1, gi))
        cells[ri][gi].append((y0, x0, str(it["text"])))
        assigned += 1
        ext = col_ext[gi]
        if ext is None:
            col_ext[gi] = [float(x0), float(x1)]
        else:
            ext[0] = min(ext[0], float(x0))
            ext[1] = max(ext[1], float(x1))

    # 二次兜底：列框按已落内容扩张（限 20% 列宽），再判越界词该进哪一列
    rescued = 0
    for it, ri in unknown:
        x0, x1 = float(it["box"][0]), float(it["box"][2])
        best: Optional[Tuple[float, int]] = None
        for ci in range(n_c):
            base = xs[ci + 1] - xs[ci]
            ext = col_ext[ci]
            lo, hi = (ext if ext else (xs[ci], xs[ci + 1]))
            pad = max(4.0, base * EXPAND_MAX)
            lo, hi = lo - pad, hi + pad
            ov = min(x1, hi) - max(x0, lo)
            if ov > 0 and (best is None or ov > best[0]):
                best = (ov, ci)
        if best is not None:
            cells[ri][best[1]].append((it["box"][1], x0, str(it["text"])))
            assigned += 1
            rescued += 1

    rows: List[List[str]] = []
    for r in cells:
        out = []
        for c in r:
            c = sorted(c)
            out.append(_join([t for _y, _x, t in c]))
        rows.append(out)
    return {"rows": rows, "assigned": assigned, "rescued": rescued,
            "unknown": len(unknown) - rescued,
            "ys": [round(y, 1) for y in ys], "xs": [round(x, 1) for x in xs]}
