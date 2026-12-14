# -*- coding: utf-8 -*-
"""按人工修订重建成稿：blocks.json + edits.json -> docx / md / 修订记录。

为什么不让工作台直接改 docx
---------------------------
docx 是"交付物"，不是"编辑源"。用 python-docx 逐段改字，遇到跨 run 的段落、
表格合并单元格、样式继承，很容易把版式改坏；而 blocks.json 是生成 docx 的
唯一输入，从它重建等于"用同一台印刷机再印一遍"，版式必然一致。

审计链怎么保持
--------------
1. 第一次改写前把 OCR 原稿另存为 out.ocr.docx，永不覆盖；
2. 每次修订写 修订记录.md（位置 / 原文 / 新文），原→新可逐条核对；
3. edits.json 只存差异（下标 -> 新文本），清空它并重建即可完全回退。
底稿 base.json 一行不动 —— 它记的是"OCR 当时看到了什么"，人工修订是另一层事实。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import docx_style
import md_out
import pdf_to_word as P


def load_blocks(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_edits(path):
    if not path or not os.path.isfile(path):
        return {"paras": {}, "cells": {}, "tables": {}}
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f) or {}
    except Exception:
        return {"paras": {}, "cells": {}, "tables": {}}
    return {"paras": dict(d.get("paras") or {}), "cells": dict(d.get("cells") or {}),
            "tables": dict(d.get("tables") or {})}


def _grid_shape(rows):
    return len(rows), max([len(r) for r in rows] or [0])


def _apply_grid(b, grid, where):
    """整表重排：增删过行列的表以网格为准，返回变更清单。

    行数/列数变了就只记"结构"这一条——插一行会让后面每行都下移，
    逐格比下去等于把整张表都算成"改了字"，修订记录当场失效。
    """
    old = [list(r) for r in (b.get("rows") or [])]
    new = [list(r) for r in grid]
    out = []
    orow, ocol = _grid_shape(old)
    nrow, ncol = _grid_shape(new)
    if (orow, ocol) != (nrow, ncol):
        bits = []
        if nrow != orow:
            bits.append(("加 %d" % (nrow - orow)) if nrow > orow else ("减 %d" % (orow - nrow)))
            bits[-1] += " 行"
        if ncol != ocol:
            bits.append(("加 %d" % (ncol - ocol)) if ncol > ocol else ("减 %d" % (ocol - ncol)))
            bits[-1] += " 列"
        out.append((where, f"{orow} 行 × {ocol} 列",
                    f"{nrow} 行 × {ncol} 列（{'，'.join(bits)}）"))
    else:
        for r in range(min(len(old), len(new))):
            for c in range(min(len(old[r]), len(new[r]))):
                if (old[r][c] or "") != (new[r][c] or ""):
                    out.append((f"{where} R{r + 1}C{c + 1}", old[r][c], new[r][c]))
    b["rows"] = new
    return out


def apply_edits(blocks, edits):
    """就地应用修订，返回变更清单 [(位置描述, 原文, 新文)]。"""
    changes = []
    paras = edits.get("paras") or {}
    cells = edits.get("cells") or {}
    tables = edits.get("tables") or {}
    for bi, b in enumerate(blocks):
        key = str(bi)
        if b.get("kind") in ("para", "heading") and key in paras:
            old = b.get("text") or ""
            new = paras[key]
            if new != old:
                changes.append((f"第 {bi + 1} 块（第 {b.get('page', 1)} 页）", old, new))
                b["text"] = new
        if b.get("kind") == "table":
            grid = tables.get(key)
            if grid:
                changes += _apply_grid(b, grid,
                                       f"第 {bi + 1} 块表格（第 {b.get('page', 1)} 页）")
                continue        # 整表已按网格重排，别再拿旧下标改一遍
            rows = b.get("rows") or []
            for r, row in enumerate(rows):
                for c in range(len(row)):
                    ck = f"{bi}:{r}:{c}"
                    if ck not in cells:
                        continue
                    new = cells[ck]
                    if new == row[c]:
                        continue
                    changes.append((f"第 {bi + 1} 块表格 R{r + 1}C{c + 1}"
                                    f"（第 {b.get('page', 1)} 页）", row[c], new))
                    row[c] = new
    return changes


def to_blocks(raw):
    out = []
    for b in raw:
        kind = b.get("kind") or "para"
        k = "para" if kind in ("para", "heading") else kind
        out.append(P.Block(y0=0.0, kind=k, text=b.get("text") or "",
                           rows=b.get("rows") or [], level=int(b.get("level") or 0),
                           page=max(0, int(b.get("page") or 1) - 1),
                           img=b.get("img") or ""))
    return out


def write_change_log(changes, out_md, edited_by=""):
    lines = ["# 人工修订记录", "",
             f"共 **{len(changes)}** 处修订。底稿与自检报告记的是 OCR 原始结果，本表记的是人工改动。",
             ""]
    if changes:
        lines += ["| # | 位置 | 原文 | 新文 |", "|---|---|---|---|"]
        for i, (where, old, new) in enumerate(changes, start=1):
            lines.append(f"| {i} | {where} | {_cell(old)} | {_cell(new)} |")
    else:
        lines.append("（无）")
    if edited_by:
        lines += ["", f"修订人：{edited_by}"]
    os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
    with open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return out_md


def _cell(s):
    return (s or "").replace("|", "\\|").replace("\n", " ")


def main(argv=None):
    ap = argparse.ArgumentParser(description="rebuild docx/md from blocks + manual edits")
    ap.add_argument("--blocks", required=True, help="blocks.json from pdf_to_word.py")
    ap.add_argument("--edits", default="", help="edits.json (para/cell overrides)")
    ap.add_argument("-o", "--output", required=True, help="output .docx/.md")
    ap.add_argument("--md", default="", help="also write markdown here")
    ap.add_argument("--log", default="", help="write 修订记录.md here")
    args = ap.parse_args(argv)

    raw = load_blocks(args.blocks)
    edits = load_edits(args.edits)
    changes = apply_edits(raw, edits)
    blocks = to_blocks(raw)

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fmt = "md" if out.lower().endswith(".md") else "docx"
    P.write_output(blocks, out, fmt)
    if args.md:
        P.write_output(blocks, os.path.abspath(args.md), "md")
    if args.log:
        write_change_log(changes, args.log)
    print(f"OK -> {out} ({len(changes)} edits applied)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
