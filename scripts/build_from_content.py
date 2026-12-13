# -*- coding: utf-8 -*-
"""
Build a high-quality Word document from a visually-proofread content.json.

This is the high-accuracy tier's renderer. The agent reads each rendered page PNG
with its vision capability, transcribes TRUSTED text into content.json (kind-tagged
blocks), then this script renders it with proper Chinese document styling.

content.json schema
-------------------
{
  "source_pdf": "D:\\...\\input.pdf",
  "title": "文档标题",              # optional, becomes doc heading
  "blocks": [
    {"kind": "ch",    "page": 1, "text": "第一章 …"},          # chapter cover title
    {"kind": "sec",   "page": 1, "text": "第一节 …"},          # section title
    {"kind": "head",  "page": 2, "text": "一、…"},              # level-1 heading
    {"kind": "sub",   "page": 2, "text": "（一）…"},            # sub item
    {"kind": "body",  "page": 2, "text": "正文段落…"},          # body paragraph
    {"kind": "body",  "page": 3, "cont": true, "text": "跨页续段下半句…"},
    {"kind": "fig",   "page": 4, "text": "图 1-1 …图注"},        # figure caption
    {"kind": "table", "page": 4, "title": "表 1-1 …",
     "header": ["列1","列2"],
     "rows": [["a","b"],["c","d"]]},
    {"kind": "notice", "page": 4, "text": "【存疑】原图字模糊，待人工确认"}  # optional
  ],
  "doubts": [  # optional doubt list, also written to a .md beside the docx
    {"page": 3, "category": "错词", "original": "…", "proposed": "…", "confidence": "低"}
  ]
}

kind: ch / sec / head / sub / body / fig / table / notice
body with cont=true merges into the previous body paragraph (no forced break).

Usage:
  python build_from_content.py content.json -o OUTPUT.docx [--no-inspect]
"""
import argparse
import json
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

import docx_style          # 定稿版式口径（A4/四号宋体/固定 21 磅/标题分级）

VALID_KINDS = {"ch", "sec", "head", "sub", "body", "fig", "table", "notice"}


def _set_run(run, name="宋体", size=10.5, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    try:
        run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    except Exception:
        pass


def _set_cn_font(style, name="宋体", size=10.5):
    style.font.name = name
    style.font.size = Pt(size)
    try:
        style._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    except Exception:
        pass


def _add_table(doc, header, rows, title=""):
    if title:
        docx_style.add_caption(doc, title)
    grid = []
    if header:
        grid.append([str(c) for c in header])
    for r in rows:
        grid.append(["" if c is None else str(c) for c in r])
    grid = [r for r in grid if any(str(c).strip() for c in r)]
    if not grid:
        return
    ncol = max(len(r) for r in grid)
    tbl = doc.add_table(rows=len(grid), cols=ncol)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(grid):
        for ci in range(ncol):
            val = row[ci] if ci < len(row) else ""
            tbl.cell(ri, ci).text = str(val)
    # 表内小四、居中、首行加粗当表头（有 header 才算）
    docx_style.style_table(tbl, header_rows=(1 if header else 0))
    gap = doc.add_paragraph()
    docx_style.fmt_para(gap)


def build(content: dict, out_path: str) -> dict:
    doc = Document()
    # 版式统一交给 docx_style（A4/四边 20mm/四号宋体/固定 21 磅/标题三级），
    # 高精度档与快档必须出一个样子，否则同一份件两条路径的成稿不一样。
    docx_style.apply_page(doc)
    docx_style.apply_styles(doc)

    title = content.get("title", "").strip()
    if title:
        docx_style.add_heading(doc, title, 1)

    blocks = content.get("blocks", [])
    last_body_para = None
    counts = {k: 0 for k in VALID_KINDS}

    for b in blocks:
        kind = str(b.get("kind", "body")).strip().lower()
        if kind not in VALID_KINDS:
            kind = "body"
        text = str(b.get("text", "") or "")

        if kind == "table":
            _add_table(doc, b.get("header", []), b.get("rows", []), b.get("title", ""))
            last_body_para = None
            counts["table"] += 1
            continue

        if kind == "body" and b.get("cont") and last_body_para is not None:
            run = last_body_para.add_run(text)
            docx_style.set_run_font(run)
            continue

        if kind == "ch":            # 1 级：章
            docx_style.add_heading(doc, text, 1)
            p = doc.paragraphs[-1]
        elif kind == "sec":         # 2 级：节
            docx_style.add_heading(doc, text, 2)
            p = doc.paragraphs[-1]
        elif kind == "head":        # 3 级：一、/（一）
            docx_style.add_heading(doc, text, 3)
            p = doc.paragraphs[-1]
        elif kind == "sub":         # 子项
            docx_style.add_heading(doc, text, 4)
            p = doc.paragraphs[-1]
        elif kind == "fig":         # 图注：四号居中
            p = docx_style.add_caption(doc, text)
        elif kind == "notice":      # 存疑提示：楷体、缩进、不参与正文合并
            p = doc.add_paragraph()
            docx_style.fmt_para(p, WD_ALIGN_PARAGRAPH.LEFT, indent_chars=2)
            docx_style.set_run_font(p.add_run(text), docx_style.BODY_PT,
                                    False, cn="楷体")
        else:                       # body
            p = docx_style.add_body(doc, text)
            last_body_para = p
        if kind != "body":
            last_body_para = None
        counts[kind] += 1

    doc.save(out_path)

    # doubt list sidecar
    doubts = content.get("doubts", [])
    if doubts:
        md_path = os.path.splitext(out_path)[0] + "_存疑清单.md"
        lines = ["# 存疑清单（看图复核）", "", "| 页码 | 类别 | 原图文字 | 拟改 | 置信度 |",
                 "|---|---|---|---|---|"]
        for d in doubts:
            lines.append("| {page} | {category} | {original} | {proposed} | {confidence} |".format(
                page=d.get("page", ""), category=d.get("category", ""),
                original=str(d.get("original", "")).replace("|", "/"),
                proposed=str(d.get("proposed", "")).replace("|", "/"),
                confidence=d.get("confidence", "")))
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    return {"counts": counts, "doubts": len(doubts), "blocks": len(blocks)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build Word from visually-proofread content.json")
    ap.add_argument("content", help="content.json path")
    ap.add_argument("-o", "--output", help="output .docx (default: alongside content)")
    ap.add_argument("--no-inspect", action="store_true", help="skip post-build self check")
    args = ap.parse_args(argv)

    cp = os.path.abspath(args.content)
    if not os.path.isfile(cp):
        print(f"ERROR: not found: {cp}")
        return 2
    with open(cp, "r", encoding="utf-8") as f:
        content = json.load(f)

    out = args.output or os.path.splitext(cp)[0] + ".docx"
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    stat = build(content, out)
    print(f"OK -> {out}")
    print("blocks={blocks} kinds={counts} doubts={doubts}".format(**stat))

    if not args.no_inspect:
        try:
            from docx import Document
            d = Document(out)
            print(f"VERIFY paragraphs={len(d.paragraphs)} tables={len(d.tables)}")
        except Exception as e:
            print(f"WARN: verify failed: {e}")
            return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
