# -*- coding: utf-8 -*-
"""
复杂页面逐行复核（本地双路径 OCR 交叉比对）。

背景：硬规则禁止把图片上传云端多模态，本地文本模型又看不了图。
      "逐行校验"采用最扎实的本地替代——同一正文行用两条不同图像路径各识别一次：
        路径A（底稿）= 原图 300DPI 直接 OCR（pdf_to_word.py 产出，见 --audit-json）
        路径B（复核）= 灰度去底色预处理后 OCR
      按坐标配对逐行比对，差异行/低置信行标为存疑，交人工对照原页 PNG 确认。

两条路径都用 PP-OCRv6 medium，同 DPI 同尺度，坐标可比；差异来自预处理，
能暴露易错字 / 断行 / 漏识，且不违反"不上传云端"的硬规则。

用法：
  python verify_lines.py PDF --audit-json AUDIT.json -o DOUBTS.md [--pages 2,5] [--threshold 0.75]
    --pages 不指定则复核全部页
退出码：0=无存疑；1=有存疑需人工确认
"""
import argparse
import difflib
import json
import os
import sys
import time
from collections import defaultdict

import fitz
import numpy as np

ENGINE_DIR = os.environ.get("PDF2WORD_ENGINE_DIR", "")
if ENGINE_DIR and os.path.isdir(ENGINE_DIR) and ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_to_word import (build_ocr, _render, _as_list, _parse_page_range,
                         _detect_table_boxes, _drop_header_footer, Line)  # noqa: E402
import deskew  # noqa: E402
import orient  # noqa: E402


def _sim(a: str, b: str) -> float:
    a = "".join((a or "").split())
    b = "".join((b or "").split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _gray_debackground(img: np.ndarray) -> np.ndarray:
    """灰度 + 去扫描底色(大尺度闭运算估背景, 除法归一化)，制造与底稿不同的识别路径。"""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    norm = cv2.divide(gray, bg, scale=255)
    out = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    return out


def _match(base_lines, verify_lines, y_tol=45.0, x_tol=140.0):
    pairs = []
    used = set()
    vgroups = defaultdict(list)
    for j, v in enumerate(verify_lines):
        vgroups[v["page"]].append(j)
    for b in base_lines:
        cands = []
        by, bx = (b["box"][1] + b["box"][3]) / 2, (b["box"][0] + b["box"][2]) / 2
        for j in vgroups.get(b["page"], []):
            if j in used:
                continue
            v = verify_lines[j]
            vy, vx = (v["box"][1] + v["box"][3]) / 2, (v["box"][0] + v["box"][2]) / 2
            dy, dx = abs(vy - by), abs(vx - bx)
            if dy <= y_tol and dx <= x_tol:
                cands.append((dy + dx, j))
        if cands:
            cands.sort()
            j = cands[0][1]
            used.add(j)
            pairs.append((b, verify_lines[j]))
    return pairs, [verify_lines[j] for j in range(len(verify_lines)) if j not in used]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Line-by-line cross-OCR verification (local only)")
    ap.add_argument("pdf")
    ap.add_argument("--audit-json", required=True)
    ap.add_argument("-o", "--output", default="")
    ap.add_argument("--pages", default="", help="1-based pages to verify; default=all")
    ap.add_argument("--threshold", type=float, default=0.75, help="similarity below this = doubt")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--table-mode", choices=["auto", "full", "none"], default="auto")
    ap.add_argument("--summary-json", default="",
                    help="dump machine-readable doubts (for the local web workbench)")
    args = ap.parse_args(argv)

    pdf = os.path.abspath(args.pdf)
    aj = os.path.abspath(args.audit_json)
    for p in (pdf, aj):
        if not os.path.isfile(p):
            print(f"ERROR: not found: {p}")
            return 2

    audit = json.load(open(aj, encoding="utf-8"))
    base_lines = [l for l in audit.get("lines", []) if not l.get("dropped")]
    # unified口径: any line the main script dropped (header/footer/chapter-heading)
    # is excluded from verify too, so it won't be reported as "extra line".
    dropped_norm = set()
    for l in audit.get("lines", []):
        if l.get("dropped"):
            dropped_norm.add("".join((l.get("text") or "").split()))
    total_pages = audit.get("pages", 0)
    verify_pages = _parse_page_range(args.pages, total_pages) if args.pages else set(range(total_pages))

    # Table regions recorded by the main run (pixel coords at ITS dpi). Borderless
    # tables included -- without them the verify pass would re-admit every cell
    # as a "body line" and report the whole table as spurious extra lines.
    audit_tables = {}
    base_dpi = float(audit.get("dpi") or 300)
    sc = float(args.dpi) / base_dpi if base_dpi else 1.0
    for t in audit.get("tables", []):
        bx = t.get("box")
        if not bx:
            continue
        pno = int(t.get("page", 0)) - 1
        audit_tables.setdefault(pno, []).append(
            (bx[0] * sc, bx[1] * sc, bx[2] * sc, bx[3] * sc))

    # 底稿坐标是 canonical 300dpi 空间（见 pdf_to_word.CANON_DPI），复核这一遍可能用
    # 别的 dpi 渲染，配对前必须把底稿框换算到同一尺度，否则 --dpi 400 会全配对失败。
    if sc != 1.0:
        for l in base_lines:
            bx = l.get("box")
            if bx:
                l["box"] = [bx[0] * sc, bx[1] * sc, bx[2] * sc, bx[3] * sc]

    print("[verify] building medium OCR engine ...")
    ocr = build_ocr(medium=True)

    doc = fitz.open(pdf)
    verify_lines = []
    t0 = time.time()
    for idx, page in enumerate(doc):
        if idx not in verify_pages:
            continue
        img = _render(page, dpi=args.dpi)
        # 主流程若给该页摆正过（整页转向 rot + 微斜 skew），底稿坐标就是"摆正后"的，
        # 复核必须在同一坐标系里做，且合成顺序相同：先整页转，再微调。
        rot = int((audit.get("rots") or {}).get(str(idx + 1)) or 0) % 360
        if rot:
            img = orient.rotate_quarter(img, rot)
        skew = float((audit.get("skews") or {}).get(str(idx + 1)) or 0.0)
        if skew:
            img = deskew.rotate_keep_size(img, skew)
        ph, pw = img.shape[:2]
        # same table exclusion as main script (ruled + borderless, from底稿)
        table_boxes = list(audit_tables.get(idx, []))
        if args.table_mode == "full":
            table_boxes.append((0, 0, pw, ph))
        elif args.table_mode == "auto":
            table_boxes += _detect_table_boxes(img)

        proc = _gray_debackground(img)
        res = ocr(proc)
        boxes = _as_list(getattr(res, "boxes", None))
        txts = _as_list(getattr(res, "txts", None))
        scores = _as_list(getattr(res, "scores", None))
        raw = []
        for li, (box, txt) in enumerate(zip(boxes, txts)):
            if not str(txt).strip():
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in table_boxes):
                continue
            raw.append(Line(idx + 1, str(txt), x0, y0, x1, y1,
                            score=float(scores[li]) if li < len(scores) else 0.0))
        # same header/footer filter as main (page height in px = ph)
        _drop_header_footer(raw, ph)
        for ln in raw:
            if ln.drop:
                continue
            verify_lines.append({
                "page": ln.page, "text": ln.text,
                "score": round(ln.score, 4),
                "box": [ln.x0, ln.y0, ln.x1, ln.y1],
            })
        print(f"[verify] page {idx+1}: {len(verify_lines)} body lines so far")

    # drop verify lines whose text was judged header/footer by the main script
    before = len(verify_lines)
    verify_lines = [v for v in verify_lines
                    if "".join(v["text"].split()) not in dropped_norm]
    if before != len(verify_lines) and os.environ.get("P2W_DEBUG"):
        print(f"[verify] excluded {before - len(verify_lines)} header/footer lines by unified口径")

    pairs, v_only = _match(base_lines, verify_lines, y_tol=45.0 * sc, x_tol=140.0 * sc)
    doubts = []
    for b, v in pairs:
        s = _sim(b["text"], v["text"])
        if s < args.threshold:
            doubts.append({
                "page": b["page"], "type": "两次识别不一致",
                "base": b["text"], "verify": v["text"],
                "sim": round(s, 3), "base_score": b.get("score"), "verify_score": v.get("score"),
            })
    vp = {p + 1 for p in verify_pages}
    for v in v_only:
        if v["page"] in vp:
            doubts.append({
                "page": v["page"], "type": "复核多出行(底稿可能漏识)",
                "base": "", "verify": v["text"], "sim": 0.0,
                "base_score": None, "verify_score": v.get("score"),
            })
    for b in base_lines:
        if b["page"] in vp and float(b.get("score", 1.0)) < 0.90:
            doubts.append({
                "page": b["page"], "type": "低置信行",
                "base": b["text"], "verify": "", "sim": 0.0,
                "base_score": b.get("score"), "verify_score": None,
            })

    out = args.output or os.path.splitext(pdf)[0] + "_doubts.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 逐行复核存疑清单\n\n")
        f.write(f"- PDF: `{pdf}`\n- 复核页: {args.pages or '全部'}\n")
        f.write(f"- 底稿引擎: {audit.get('engine')} | 复核路径: PP-OCRv6-medium + 灰度去底色\n")
        f.write(f"- 相似阈值: {args.threshold} | 存疑 {len(doubts)} 处 | 耗时 {time.time()-t0:.1f}s\n\n")
        if not doubts:
            f.write("✅ 两条路径识别一致，未发现需人工确认的行。\n")
        else:
            f.write("> 复核口径：对照原页渲染 PNG 逐行看，错字只按原图改，不臆改。\n")
            f.write("> 存疑分类：错词 / 上标 / 残段 / 碎片 / 叠字 / 归属存疑。\n\n")
            f.write("| 页 | 类别 | 底稿 | 复核 | 相似度 | 置信度(底/复) |\n")
            f.write("|---|---|---|---|---|---|\n")
            for d in sorted(doubts, key=lambda x: (x["page"], x["type"])):
                f.write(f"| {d['page']} | {d['type']} | {d['base'][:40]} | {d['verify'][:40]} | "
                        f"{d['sim']} | {d['base_score']}/{d['verify_score']} |\n")
    print(f"doubts -> {out}")
    print(f"pairs={len(pairs)} v_only={len(v_only)} doubts={len(doubts)} elapsed={time.time()-t0:.1f}s")

    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump({
                "ok": not doubts,
                "pdf": pdf,
                "pages": sorted(vp),
                "pairs": len(pairs),
                "verify_only": len(v_only),
                "doubts": doubts,
                "output": out,
            }, f, ensure_ascii=False, indent=2)
    return 1 if doubts else 0


if __name__ == "__main__":
    sys.exit(main())
