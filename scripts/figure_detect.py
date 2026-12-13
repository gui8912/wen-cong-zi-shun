# -*- coding: utf-8 -*-
"""复杂图形检测：流程图 / 示意图 / 架构图 -> 截图插入 Word 对应位置。

为什么有这个：OCR 只认文字。流程图、示意图这类"信息在图形和连线上"的
内容，会被 OCR 拆成一堆孤立短段（框里的字、箭头旁的字），表格模型也
还原不了。与其硬把图形转成文字，不如**把那一块原样截下来放进 Word**，
读者看到的就是原图的框、线、箭头，位置也和原文一致。

判据只依赖 PDF 本身的排版事实，不认模板：
  1. PDF 里的矢量绘图（page.get_drawings）：流程图多为矢量矩形 + 连线，
     把空间上聚在一起的 path 归并成一簇，>=3 个形状且够大才算图。
  2. 嵌入位图（page.get_image_info）：整幅插图直接算图形区。
  3. 排除表格区（调用方传入 canonical box）：表格线也是矢量矩形，
     但那部分已由表格 reconstruction 处理，不能重复截。

坐标统一到 canonical 300dpi 像素空间（与 Line/Table/base.json 一致）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CANON_DPI = 300
PT2PX = CANON_DPI / 72.0

MIN_SHAPES = 3          # 一簇至少几个矢量形状才算图
MIN_W_FRAC = 0.06       # 图宽占页宽下限（小于此为图标/装饰）
MIN_H_FRAC = 0.03       # 图高占页高下限
CLUSTER_GAP_FRAC = 0.10  # 聚合间距占页高比例：流程图框间距较大，需放宽才能连成一簇
CLUSTER_GAP_MIN = 120.0  # 聚合间距下限（canonical px）
EXCLUDE_TABLE_IOU = 0.35  # 与表格重叠超过此比例 -> 判为表格一部分，不截


def _pt_rect_to_box(r, k=PT2PX) -> List[float]:
    x0, y0, x1, y1 = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    return [x0 * k, y0 * k, x1 * k, y1 * k]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(ua, ub)


def _union_clusters(rects: List[List[float]], gap: float) -> List[List[List[float]]]:
    """空间上相近/重叠的矩形归并成一簇（流程图各框 + 连线）。"""
    n = len(rects)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            a, b = rects[i], rects[j]
            close_x = not (a[2] + gap < b[0] or b[2] + gap < a[0])
            close_y = not (a[3] + gap < b[1] or b[3] + gap < a[1])
            if close_x and close_y:
                union(i, j)
    groups: Dict[int, List[List[float]]] = {}
    for i, r in enumerate(rects):
        groups.setdefault(find(i), []).append(r)
    return list(groups.values())


def detect_figures(page, page_w_px: float, page_h_px: float,
                   table_boxes: Optional[Sequence[Sequence[float]]] = None,
                   text_lines: Optional[Sequence[Dict[str, Any]]] = None,
                   debug: bool = False) -> List[Dict[str, Any]]:
    """返回该页的图形区列表（canonical 300dpi box + 来源）。

    text_lines：本页 OCR 行（带 text/box）。用于文字密度判别——簇内文字
    又多又长的是表格（交给表格流水线），文字稀疏的才是流程图/示意图。
    """
    out: List[Dict[str, Any]] = []
    tbl = [list(b) for b in (table_boxes or [])]

    def overlaps_table(box):
        return any(_iou(box, t) >= EXCLUDE_TABLE_IOU for t in tbl)

    # 1) 矢量绘图聚簇
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    rects: List[List[float]] = []
    for d in drawings or []:
        r = d.get("rect") if isinstance(d, dict) else None
        if r is None:
            continue
        box = _pt_rect_to_box(r)
        w, h = box[2] - box[0], box[3] - box[1]
        # 跳过退化到零面积的点；细线（连线）也纳入，作为框之间的聚合桥梁
        if w < 2 and h < 2:
            continue
        if w > page_w_px * 0.95 and h > page_h_px * 0.95:
            continue
        rects.append(box)
    gap = max(CLUSTER_GAP_MIN, page_h_px * CLUSTER_GAP_FRAC)
    for grp in _union_clusters(rects, gap):
        if len(grp) < MIN_SHAPES:
            continue
        x0 = min(r[0] for r in grp); y0 = min(r[1] for r in grp)
        x1 = max(r[2] for r in grp); y1 = max(r[3] for r in grp)
        box = [x0, y0, x1, y1]
        w, h = x1 - x0, y1 - y0
        if w < page_w_px * MIN_W_FRAC or h < page_h_px * MIN_H_FRAC:
            continue
        if overlaps_table(box):
            continue
        # 文字密度判据：簇内若有大量长文字行 -> 是表格，让位给表格流水线。
        # 流程图只有框里几个短标签，文字总量小。
        if text_lines:
            inside = 0
            text_chars = 0
            for ln in text_lines:
                lb = ln.get("box")
                if not lb or len(lb) != 4:
                    continue
                cx = (lb[0] + lb[2]) / 2.0
                cy = (lb[1] + lb[3]) / 2.0
                if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                    inside += 1
                    text_chars += len(str(ln.get("text", "")))
            # 表格单元格通常 >=6 行且总字数多；流程图标签短、行数少
            if inside >= 8 and text_chars >= 120:
                if debug:
                    print(f"[figure] vector cluster rejected (text-heavy): "
                          f"{inside} lines / {text_chars} chars")
                continue
        out.append({"box": [round(v, 1) for v in box], "source": "vector",
                    "shapes": len(grp)})

    # 2) 嵌入位图（大图才算，排除小图标）
    try:
        infos = page.get_image_info(xrefs=False)
    except Exception:
        infos = []
    for im in infos or []:
        b = im.get("bbox")
        if not b:
            continue
        box = _pt_rect_to_box(b)
        w, h = box[2] - box[0], box[3] - box[1]
        # 嵌入位图多为**公章 / 扫描插图 / logo**，不是流程图：
        #   - 面积要够大（>=8% 页面），排除小图标；
        #   - 区域内不能有已识别的正文文字（公章上压着日期/编号，有字 -> 不是纯插图）。
        # 宁可漏截一张插图，也不能把公章当图、更不能因此删掉压在章上的真数据。
        if w * h < page_w_px * page_h_px * 0.08:
            continue
        if overlaps_table(box):
            continue
        if text_lines:
            has_text = False
            for ln in text_lines:
                lb = ln.get("box")
                if not lb or len(lb) != 4:
                    continue
                cx, cy = (lb[0] + lb[2]) / 2.0, (lb[1] + lb[3]) / 2.0
                if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                    has_text = True
                    break
            if has_text:
                if debug:
                    print(f"[figure] embedded image rejected (has overlaid text): "
                          f"{[round(v) for v in box]}")
                continue
        out.append({"box": [round(v, 1) for v in box], "source": "image"})

    # 合并互相重叠的候选（矢量 + 位图可能指同一块）
    merged: List[Dict[str, Any]] = []
    for f in sorted(out, key=lambda f: -(f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])):
        if any(_iou(f["box"], m["box"]) >= 0.6 for m in merged):
            continue
        merged.append(f)
    if debug:
        for f in merged:
            print(f"[figure] page box={f['box']} source={f['source']}")
    return merged


def reject_figure_table_boxes(page, table_boxes: Sequence[Sequence[float]],
                              debug: bool = False):
    """从表格框列表中剔除"其实是流程图"的区域。

    投影法会把流程图当成表格（几个矩形框线 + 竖连线，看着像 4 行 1 列）。
    区分点：
      - 表格：横线**贯通**整个区域宽度（长度接近区域宽）；
      - 流程图：每个框是**局部小矩形**（宽度只占区域一部分），纵向排列，
        彼此之间有空隙，还有细连线。
    若一个 table_box 内有 >=3 个这样的"局部小矩形"，且贯通长线很少，
    判为图形，交回图形截图流水线。
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return list(table_boxes)
    kept = []
    for tb in table_boxes:
        x0, y0, x1, y1 = [float(v) for v in tb]
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            kept.append(tb)
            continue
        small_rects = 0
        full_lines = 0
        for d in drawings or []:
            r = d.get("rect") if isinstance(d, dict) else None
            if r is None:
                continue
            rx0, ry0, rx1, ry1 = (float(r[0]) * PT2PX, float(r[1]) * PT2PX,
                                  float(r[2]) * PT2PX, float(r[3]) * PT2PX)
            cx, cy = (rx0 + rx1) / 2, (ry0 + ry1) / 2
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            rw, rh = rx1 - rx0, ry1 - ry0
            # 表格行线：又长又薄（高度只有几 px）。流程图节点：是真矩形，有明显高度。
            if rw >= bw * 0.75 and rh <= 8.0:
                full_lines += 1           # 贯通横线（表格行线）
            elif 15.0 <= rh <= bh * 0.4 and rw >= rh * 1.2:
                small_rects += 1          # 有高度的宽扁小框（流程图节点）
        if small_rects >= 3 and small_rects > full_lines:
            if debug:
                print(f"[figure] table box {[round(v) for v in tb]} "
                      f"rejected: {small_rects} small rects vs {full_lines} full lines")
            continue
        kept.append(tb)
    return kept


def lines_in_figures(lines: Sequence[Any], figures: Sequence[Dict[str, Any]]) -> set:
    """返回落在图形区内的行 id，供调用方从正文流里剔除（避免图内文字重复成孤立段）。"""
    ids = set()
    for ln in lines:
        bx = getattr(ln, "box", None)
        if bx is None:
            x0, y0, x1, y1 = ln.x0, ln.y0, ln.x1, ln.y1
        else:
            x0, y0, x1, y1 = bx
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for fg in figures:
            fb = fg["box"]
            if fb[0] <= cx <= fb[2] and fb[1] <= cy <= fb[3]:
                ids.add(id(ln))
                break
    return ids
