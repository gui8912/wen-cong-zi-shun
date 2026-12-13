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
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_run(p.add_run(title), name="宋体", size=10.5, bold=True)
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
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(grid):
        for ci in range(ncol):
            cell = tbl.cell(ri, ci)
            val = row[ci] if ci < len(row) else ""
            cell.text = ""
            para = cell.paragraphs[0]
            run = para.add_run(str(val))
            _set_run(run, size=10, bold=(ri == 0 and bool(header)))
    doc.add_paragraph()


def build(content: dict, out_path: str) -> dict:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(3.0)

    normal = doc.styles["Normal"]
    _set_cn_font(normal, "宋体", 10.5)
    normal.paragraph_format.line_spacing = 1.4

    title = content.get("title", "").strip()
    if title:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(12)
        _set_run(p.add_run(title), name="黑体", size=18, bold=True)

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
            last_body_para.add_run(text)
            continue

        p = doc.add_paragraph()
        pf = p.paragraph_format
        if kind == "ch":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.space_before = Pt(18)
            pf.space_after = Pt(12)
            _set_run(p.add_run(text), name="黑体", size=16, bold=True)
        elif kind == "sec":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.space_before = Pt(12)
            pf.space_after = Pt(8)
            _set_run(p.add_run(text), name="黑体", size=14, bold=True)
        elif kind == "head":
            pf.space_before = Pt(8)
            _set_run(p.add_run(text), name="黑体", size=12, bold=True)
        elif kind == "sub":
            pf.first_line_indent = Cm(0.74)
            _set_run(p.add_run(text), name="宋体", size=10.5, bold=True)
        elif kind == "fig":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.space_before = Pt(4)
            pf.space_after = Pt(8)
            _set_run(p.add_run(text), name="宋体", size=9.5)
        elif kind == "notice":
            pf.left_indent = Cm(0.5)
            _set_run(p.add_run(text), name="楷体", size=10, bold=False)
        else:  # body
            pf.first_line_indent = Cm(0.74)
            pf.space_after = Pt(2)
            _set_run(p.add_run(text), name="宋体", size=10.5)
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
